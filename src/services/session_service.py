"""Session management (sections 4.6, 4.7 and decisions 5 and 8).

Rules (event time, not wall-clock time):
  * one ACTIVE session per user (partial unique index);
  * a session expires when the next event/request comes more than
    ``timeout_minutes`` after its last interaction;
  * an event older than ``started_at - timeout`` is a *late* event: it is
    stored and used for long-term updates but does not change the session;
  * every state change increments ``session_version`` (optimistic check by
    SQLAlchemy); writers also lock the user row, which serialises concurrent
    updates of the same user while different users proceed in parallel.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.models.recommendation import CandidateGeneration, UserSession
from src.models.user import User
from src.recommendation.session.state import SessionCandidateRow, SessionEvent, SessionState
from src.repositories.recommendation_repository import CandidateRow
from src.services.engine_context import EngineContext


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SessionService:
    def __init__(self, db: Session, ctx: EngineContext):
        self.db = db
        self.ctx = ctx
        self.timeout = timedelta(minutes=ctx.cfg.session.timeout_minutes)

    # -------------------------------------------------------------- lookups
    def lock_user(self, user_id: int) -> None:
        found = self.db.execute(
            select(User.user_id).where(User.user_id == user_id).with_for_update()
        ).scalar()
        if found is None:
            raise ValueError(f"User {user_id} does not exist")

    def active_session(self, user_id: int) -> UserSession | None:
        return self.db.scalar(
            select(UserSession).where(UserSession.user_id == user_id, UserSession.status == "ACTIVE")
        )

    def latest_session(self, user_id: int) -> UserSession | None:
        return self.db.scalar(
            select(UserSession).where(UserSession.user_id == user_id)
            .order_by(UserSession.session_id.desc()).limit(1)
        )

    def is_expired(self, session: UserSession, at: datetime) -> bool:
        return at > session.last_interaction_at + self.timeout

    def is_late(self, session: UserSession, at: datetime) -> bool:
        return at < session.started_at - self.timeout

    # ------------------------------------------------------------ lifecycle
    def expire(self, session: UserSession, status: str = "EXPIRED") -> None:
        session.status = status
        session.ended_at = min(session.last_interaction_at + self.timeout, utcnow())
        session.updated_at = utcnow()
        self.db.flush()

    def open(
        self,
        user_id: int,
        at: datetime,
        generation: CandidateGeneration,
        exploration: list[CandidateRow],
    ) -> UserSession:
        session = UserSession(
            user_id=user_id,
            pipeline_run_id=self.ctx.pipeline_run_id,
            generation_id=generation.generation_id,
            status="ACTIVE",
            started_at=at,
            last_interaction_at=at,
        )
        self.db.add(session)
        self.db.flush()
        self._replace_candidates(session.session_id, self._seed_rows(exploration), generation.generation_id)
        return session

    def get_or_open(
        self,
        user_id: int,
        at: datetime,
        generation: CandidateGeneration,
        exploration: list[CandidateRow],
    ) -> tuple[UserSession, bool]:
        """Return the valid ACTIVE session at time ``at`` (creating one if needed)."""
        session = self.active_session(user_id)
        if session is not None and not self.is_expired(session, at):
            self._align_generation(session, generation, exploration)
            return session, False
        self.lock_user(user_id)
        session = self.active_session(user_id)  # re-check after acquiring the lock
        if session is not None and self.is_expired(session, at):
            self.expire(session)
            session = None
        if session is None:
            return self.open(user_id, at, generation, exploration), True
        self._align_generation(session, generation, exploration)
        return session, False

    def _align_generation(self, session: UserSession, generation: CandidateGeneration,
                          exploration: list[CandidateRow]) -> None:
        """A new snapshot or a refreshed user generation re-seeds the session pool.

        Genre states and session events are kept; only the Exploration Pool copy
        is replaced, so the session never mixes candidates of two versions.
        """
        if session.generation_id == generation.generation_id and session.pipeline_run_id == self.ctx.pipeline_run_id:
            return
        session.generation_id = generation.generation_id
        session.pipeline_run_id = self.ctx.pipeline_run_id
        session.updated_at = utcnow()
        self._replace_candidates(session.session_id, self._seed_rows(exploration), generation.generation_id)
        self.db.flush()

    def close(self, session: UserSession) -> None:
        self.expire(session, status="CLOSED")

    def expire_stale(self, now: datetime | None = None, recent_days: int = 7) -> int:
        """Expire real-time sessions idle for longer than the timeout.

        Only sessions active within ``recent_days`` are touched: simulated
        sessions that replay historical timestamps are handled lazily.
        """
        now = now or utcnow()
        result = self.db.execute(
            text(
                """
                UPDATE app.user_sessions
                SET status = 'EXPIRED', ended_at = last_interaction_at + :timeout,
                    session_version = session_version + 1, updated_at = NOW()
                WHERE status = 'ACTIVE'
                  AND last_interaction_at < :now - :timeout
                  AND last_interaction_at > :now - :recent
                """
            ),
            {"now": now, "timeout": self.timeout, "recent": timedelta(days=recent_days)},
        )
        return result.rowcount or 0

    # ---------------------------------------------------------------- state
    @staticmethod
    def _seed_rows(exploration: list[CandidateRow]) -> list[SessionCandidateRow]:
        return [
            SessionCandidateRow(
                movie_id=row.movie_id, group=row.exploration_group or "UNEXPLORED", origin="INITIAL",
                base_score=float(row.base_score), cf_score=float(row.cf_score),
                current_score=float(row.base_score),
            )
            for row in exploration
        ]

    def load_state(self, session: UserSession) -> SessionState:
        catalog = self.ctx.catalog
        state = SessionState.new(catalog.n_genres)
        for genre_id, score, baseline, count, last_at in self.db.execute(
            text(
                "SELECT genre_id, interest_score, baseline_score, interaction_count, last_interaction_at "
                "FROM app.session_genre_states WHERE session_id = :s"
            ),
            {"s": session.session_id},
        ):
            g = catalog.genre_index.get(int(genre_id))
            if g is not None:
                state.genre_scores[g] = score
                state.genre_baseline[g] = baseline
                state.genre_counts[g] = count
                state.genre_last_at[g] = last_at
        state.events = [
            SessionEvent(int(movie_id), float(signal), occurred_at)
            for movie_id, signal, occurred_at in self.db.execute(
                text(
                    """
                    SELECT i.movie_id, si.session_signal, i.occurred_at
                    FROM app.session_interactions si
                    JOIN core.interactions i ON i.interaction_id = si.interaction_id
                    WHERE si.session_id = :s ORDER BY si.sequence_no
                    """
                ),
                {"s": session.session_id},
            )
        ]
        state.candidates = [
            SessionCandidateRow(int(m), g, o, float(b), float(c), float(cur))
            for m, g, o, b, c, cur in self.db.execute(
                text(
                    "SELECT movie_id, exploration_group, origin, base_score, cf_score, current_score "
                    "FROM app.session_candidates WHERE session_id = :s ORDER BY rank"
                ),
                {"s": session.session_id},
            )
        ]
        state.initial_group_counts = self._initial_group_counts(session)
        state.interaction_count = session.interaction_count
        state.positive_count = session.positive_count
        state.positives_since_refresh = session.positives_since_refresh
        state.refresh_count = session.refresh_count
        state.last_interaction_at = session.last_interaction_at
        return state

    def _initial_group_counts(self, session: UserSession) -> dict[str, int]:
        if session.generation_id is None:
            return {}
        rows = self.db.execute(
            text(
                "SELECT exploration_group, COUNT(*) FROM app.user_candidates "
                "WHERE generation_id = :g AND pool_type = 'EXPLORATION' GROUP BY exploration_group"
            ),
            {"g": session.generation_id},
        ).all()
        return {group: int(count) for group, count in rows}

    def save_state(
        self,
        session: UserSession,
        state: SessionState,
        new_links: list[tuple[int, float]],
        candidates_changed: bool,
        refreshed_at: datetime | None = None,
    ) -> None:
        """Persist the working copy; bumps session_version (optimistic check)."""
        catalog = self.ctx.catalog
        start_seq = session.interaction_count  # persisted count before this batch
        for offset, (interaction_id, signal) in enumerate(new_links, start=1):
            self.db.execute(
                text(
                    "INSERT INTO app.session_interactions(session_id, interaction_id, sequence_no, session_signal) "
                    "VALUES (:s, :i, :n, :sig)"
                ),
                {"s": session.session_id, "i": interaction_id, "n": start_seq + offset, "sig": signal},
            )
        params = [
            {
                "s": session.session_id, "g": int(catalog.genre_ids[g]),
                "score": float(state.genre_scores[g]), "base": float(state.genre_baseline[g]),
                "count": int(state.genre_counts[g]), "last": state.genre_last_at[g],
            }
            for g in np.flatnonzero((state.genre_counts > 0) | (state.genre_baseline != 0))
        ]
        if params:
            self.db.execute(
                text(
                    """
                    INSERT INTO app.session_genre_states
                        (session_id, genre_id, interest_score, baseline_score, interaction_count,
                         last_interaction_at, updated_at)
                    VALUES (:s, :g, :score, :base, :count, :last, NOW())
                    ON CONFLICT (session_id, genre_id) DO UPDATE SET
                        interest_score = EXCLUDED.interest_score,
                        baseline_score = EXCLUDED.baseline_score,
                        interaction_count = EXCLUDED.interaction_count,
                        last_interaction_at = EXCLUDED.last_interaction_at,
                        updated_at = NOW()
                    """
                ),
                params,
            )
        if candidates_changed:
            self._replace_candidates(session.session_id, state.candidates, session.generation_id)
        if refreshed_at is not None:
            session.last_refresh_at = refreshed_at
        session.interaction_count = state.interaction_count
        session.positive_count = state.positive_count
        session.positives_since_refresh = state.positives_since_refresh
        session.refresh_count = state.refresh_count
        if state.last_interaction_at is not None and state.last_interaction_at > session.last_interaction_at:
            session.last_interaction_at = state.last_interaction_at
        session.updated_at = utcnow()
        self.db.flush()

    def _replace_candidates(self, session_id: int, rows: list[SessionCandidateRow], generation_id: int | None) -> None:
        self.db.execute(text("DELETE FROM app.session_candidates WHERE session_id = :s"), {"s": session_id})
        if not rows:
            return
        ordered = sorted(rows, key=lambda r: -r.current_score)
        self.db.execute(
            text(
                """
                INSERT INTO app.session_candidates
                    (session_id, movie_id, exploration_group, origin, base_score, cf_score,
                     current_score, rank, generation_id)
                VALUES (:s, :m, :g, :o, :b, :c, :cur, :r, :gen)
                """
            ),
            [
                {"s": session_id, "m": r.movie_id, "g": r.group, "o": r.origin, "b": r.base_score,
                 "c": r.cf_score, "cur": r.current_score, "r": rank, "gen": generation_id}
                for rank, r in enumerate(ordered, start=1)
            ],
        )
