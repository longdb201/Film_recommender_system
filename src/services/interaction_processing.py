"""Online processing of new interactions (sections 5.2, 6.2, 6.3).

record() is the single entry point for APP and SIMULATOR interactions:
validate -> lock user -> de-duplicate -> insert -> session update (EMA,
refresh trigger) -> commit -> schedule background work. A batch is processed
in time order inside one transaction; the heavy long-term work is deferred to
background jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.models.interaction import Interaction
from src.models.movie import Movie
from src.recommendation.session.refresh import mark_refreshed, refresh_exploration, should_refresh
from src.recommendation.session.state import SessionEvent, apply_event
from src.recommendation.signals import EVENT_TYPES, session_signal
from src.services.engine_context import EngineContext, engine_cache
from src.services.job_service import JobService
from src.services.session_service import SessionService, utcnow
from src.services.user_state_service import UserStateService

MAX_BATCH_SIZE = 1000


class InteractionValidationError(ValueError):
    pass


@dataclass
class InteractionInput:
    movie_id: int
    event_type: str = "RATING"
    rating: float | None = None
    occurred_at: datetime | None = None
    source_record_key: str | None = None


@dataclass
class InteractionOutcome:
    interaction_id: int
    movie_id: int
    event_type: str
    rating: float | None
    occurred_at: datetime
    duplicate: bool = False
    session_id: int | None = None
    attached: bool = False
    late: bool = False
    session_signal: float | None = None
    refresh: dict | None = None


@dataclass
class RecordResult:
    outcomes: list[InteractionOutcome] = field(default_factory=list)
    session_id: int | None = None
    session_version: int | None = None
    sessions_opened: int = 0
    refreshes: int = 0
    jobs: list[str] = field(default_factory=list)
    engine_ready: bool = True


def _validate(item: InteractionInput, source: str, now: datetime, skew: timedelta) -> None:
    if item.event_type not in EVENT_TYPES:
        raise InteractionValidationError(f"Unsupported event_type {item.event_type!r}")
    if item.event_type == "RATING":
        if item.rating is None:
            raise InteractionValidationError("RATING events require a rating")
        value = float(item.rating)
        if not 0.5 <= value <= 5.0 or abs(value * 2 - round(value * 2)) > 1e-9:
            raise InteractionValidationError("rating must be between 0.5 and 5.0 in steps of 0.5")
    elif item.rating is not None:
        raise InteractionValidationError(f"{item.event_type} events must not carry a rating")
    if item.occurred_at is not None:
        if item.occurred_at.tzinfo is None:
            item.occurred_at = item.occurred_at.replace(tzinfo=timezone.utc)
        if source == "APP" and item.occurred_at > now + skew:
            raise InteractionValidationError("occurred_at cannot be in the future")


class InteractionProcessor:
    def __init__(self, db: Session):
        self.db = db

    def record(
        self,
        user_id: int,
        items: list[InteractionInput],
        *,
        source: str = "APP",
        simulation_run_id: int | None = None,
        enqueue_background: bool = True,
    ) -> RecordResult:
        if not items:
            raise InteractionValidationError("No interactions given")
        if len(items) > MAX_BATCH_SIZE:
            raise InteractionValidationError(f"At most {MAX_BATCH_SIZE} interactions per batch")
        if source == "SIMULATOR" and simulation_run_id is None:
            raise InteractionValidationError("SIMULATOR interactions require simulation_run_id")
        now = utcnow()
        ctx = engine_cache.get(self.db, required=False)
        skew = timedelta(minutes=ctx.cfg.session.max_future_skew_minutes if ctx else 5)
        for item in items:
            _validate(item, source, now, skew)
            if item.occurred_at is None:
                item.occurred_at = now

        movie_ids = {int(i.movie_id) for i in items}
        found = set(self.db.scalars(select(Movie.movie_id).where(Movie.movie_id.in_(movie_ids))))
        missing = movie_ids - found
        if missing:
            raise InteractionValidationError(f"Unknown movie ids: {sorted(missing)}")

        try:
            result = self._record(user_id, items, source, simulation_run_id, ctx)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        if enqueue_background and ctx is not None:
            result.jobs = self._schedule_background(user_id, result, ctx)
        return result

    # ------------------------------------------------------------------ core
    def _record(self, user_id, items, source, simulation_run_id, ctx: EngineContext | None) -> RecordResult:
        result = RecordResult(engine_ready=ctx is not None)
        if ctx is not None:
            sessions = SessionService(self.db, ctx)
            sessions.lock_user(user_id)
        else:
            self.db.execute(text("SELECT 1 FROM core.users WHERE user_id = :u FOR UPDATE"), {"u": user_id})

        ordered = sorted(enumerate(items), key=lambda pair: pair[1].occurred_at)
        keys = [it.source_record_key for _, it in ordered if it.source_record_key]
        existing = {}
        if keys:
            existing = {
                row.source_record_key: row
                for row in self.db.scalars(select(Interaction).where(Interaction.source_record_key.in_(keys)))
            }

        new_rows: list[tuple[int, Interaction]] = []
        outcomes: dict[int, InteractionOutcome] = {}
        seen_keys: set[str] = set()
        for index, item in ordered:
            key = item.source_record_key
            if key and (key in existing or key in seen_keys):
                row = existing.get(key)
                outcomes[index] = InteractionOutcome(
                    interaction_id=row.interaction_id if row else -1, movie_id=item.movie_id,
                    event_type=item.event_type, rating=item.rating, occurred_at=item.occurred_at,
                    duplicate=True,
                )
                continue
            if key:
                seen_keys.add(key)
            row = Interaction(
                user_id=user_id, movie_id=item.movie_id, event_type=item.event_type,
                rating=item.rating, occurred_at=item.occurred_at, source=source,
                simulation_run_id=simulation_run_id if source == "SIMULATOR" else None,
                source_record_key=key,
            )
            self.db.add(row)
            new_rows.append((index, row))
        self.db.flush()
        for index, row in new_rows:
            outcomes[index] = InteractionOutcome(
                interaction_id=row.interaction_id, movie_id=row.movie_id, event_type=row.event_type,
                rating=None if row.rating is None else float(row.rating), occurred_at=row.occurred_at,
            )

        if ctx is not None and new_rows:
            self._update_sessions(user_id, new_rows, outcomes, result, ctx, sessions)
        result.outcomes = [outcomes[i] for i in range(len(items))]
        return result

    def _update_sessions(self, user_id, new_rows, outcomes, result, ctx, sessions: SessionService) -> None:
        cfg, catalog = ctx.cfg, ctx.catalog
        users = UserStateService(self.db, ctx)
        generation = users.ensure_generation(user_id)
        user_ctx = None
        exploration_rows = None

        session = sessions.active_session(user_id)
        state = sessions.load_state(session) if session else None
        links: list[tuple[int, float]] = []
        changed = False
        refreshed_at = None

        def flush_current():
            nonlocal links, changed, refreshed_at
            if session is not None and state is not None:
                sessions.save_state(session, state, links, changed, refreshed_at)
            links, changed, refreshed_at = [], False, None

        for index, row in new_rows:
            at = row.occurred_at
            if session is not None and sessions.is_expired(session, at):
                flush_current()
                sessions.expire(session)
                session, state = None, None
            if session is None:
                if exploration_rows is None:
                    user_ctx = users.user_context(user_id, generation)
                    exploration_rows = user_ctx.exploration
                session = sessions.open(user_id, at, generation, exploration_rows)
                state = sessions.load_state(session)
                result.sessions_opened += 1
            elif sessions.is_late(session, at):
                outcomes[index].late = True
                continue

            signal = session_signal(row.event_type, None if row.rating is None else float(row.rating), cfg.signals)
            apply_event(state, catalog.genre_mask_of(row.movie_id), SessionEvent(row.movie_id, signal, at), cfg.session)
            links.append((row.interaction_id, signal))
            outcome = outcomes[index]
            outcome.session_id, outcome.attached, outcome.session_signal = session.session_id, True, signal

            decision = should_refresh(state, cfg)
            outcome.refresh = {"triggered": decision.triggered, "reason": decision.reason,
                               "max_change": round(decision.max_change, 4), "positives": decision.positives}
            if decision.triggered:
                if user_ctx is None:
                    user_ctx = users.user_context(user_id, generation)
                excluded_ids = user_ctx.excluded_ids | user_ctx.preference_ids | {r.movie_id for _, r in new_rows}
                refresh = refresh_exploration(
                    state, user_ctx.profile, catalog, catalog.mask_of(excluded_ids),
                    users.cf_scorer(generation), cfg,
                )
                mark_refreshed(state)
                changed, refreshed_at = True, at
                result.refreshes += 1
                outcome.refresh.update({"replaced": refresh.replaced, "added": refresh.added,
                                        "removed": refresh.removed,
                                        "hot_genres": [catalog.genre_names[g] for g in refresh.hot_genres]})
        flush_current()
        if session is not None:
            result.session_id = session.session_id
            result.session_version = session.session_version

    # ------------------------------------------------------------ background
    def _schedule_background(self, user_id: int, result: RecordResult, ctx: EngineContext) -> list[str]:
        new = [o for o in result.outcomes if not o.duplicate]
        if not new:
            return []
        jobs = JobService(self.db)
        scheduled = []
        try:
            users = UserStateService(self.db, ctx)
            generation = users.repo.current_generation(ctx.pipeline_run_id, user_id)
            visible_count, rating_count = users.repo.visible_counts(user_id, ctx.dataset_id)
            bg = ctx.cfg.background
            if generation is not None:
                cold_ready = generation.strategy == "COLD_START" and rating_count >= bg.fold_in_min_ratings
                drift = visible_count - generation.visible_interaction_count >= bg.refresh_every_interactions
                if cold_ready or drift:
                    jobs.enqueue("REFRESH_USER", {"user_id": user_id}, dedup_key=f"user:{user_id}")
                    scheduled.append("REFRESH_USER")
            catalog = ctx.catalog
            for o in new:
                pos = catalog.movie_index.get(o.movie_id)
                if o.event_type == "RATING" and (pos is None or not catalog.has_cf[pos]):
                    jobs.enqueue("REFRESH_MOVIE_STATS", {"movie_ids": [o.movie_id]}, dedup_key=f"movie:{o.movie_id}")
                    scheduled.append("REFRESH_MOVIE_STATS")
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return scheduled
