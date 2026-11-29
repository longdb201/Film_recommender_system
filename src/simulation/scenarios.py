"""Simulation scenarios (section 7.3).

Every scenario replays original MovieLens interactions of the SIMULATION split
(user, movie, rating and timestamp unchanged) through the same online
services as the application. Replayed rows are written with
source = 'SIMULATOR' and the run's simulation_run_id; their
source_record_key ``sim:<original interaction id>`` makes each original
interaction replayable at most once (time moves forward).
"""

from __future__ import annotations

import random
import time
from datetime import timedelta

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.models.simulation_run import SimulationRun
from src.recommendation.candidate_generation.scoring import topic_scores
from src.recommendation.config import Variant
from src.recommendation.ranking.ranker import new_movie_candidates
from src.services.interaction_processing import InteractionInput, InteractionProcessor
from src.services.movie_service import MovieService
from src.services.recommendation_service import MovieFeatureService, RecommendationService
from src.services.user_service import UserService
from src.services.user_state_service import UserStateService

SIM_ROWS_SQL = """
    SELECT i.interaction_id, i.user_id, i.movie_id, i.rating::float8, i.occurred_at
    FROM ml.dataset_interactions di
    JOIN core.interactions i ON i.interaction_id = di.interaction_id
    WHERE di.dataset_id = :d AND di.split_type = 'SIMULATION'
      AND NOT EXISTS (SELECT 1 FROM core.interactions r WHERE r.source_record_key = 'sim:' || i.interaction_id)
"""


def _top_ids(response: dict) -> list[int]:
    return [item["movie"]["movie_id"] for item in response["items"]]


def _jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def _holdout_users(db: Session, dataset_id: int) -> list[int]:
    cfg = db.execute(text("SELECT split_config FROM ml.dataset_versions WHERE dataset_id = :d"),
                     {"d": dataset_id}).scalar_one()
    return [int(u) for u in (cfg or {}).get("holdout_user_ids", [])]


class Scenarios:
    def __init__(self, db: Session, run: SimulationRun, dataset_id: int):
        self.db = db
        self.run = run
        self.dataset_id = dataset_id
        self.params = dict(run.parameters or {})
        self.rng = random.Random(self.params.get("seed", 42))
        self.recs = RecommendationService(db)
        self.processor = InteractionProcessor(db)

    def _replay(self, user_id: int, rows, key_prefix: str = "sim:") -> tuple[int, dict]:
        inputs = [InteractionInput(movie_id=r[2], event_type="RATING", rating=r[3], occurred_at=r[4],
                                   source_record_key=f"{key_prefix}{r[0]}") for r in rows]
        result = self.processor.record(user_id, inputs, source="SIMULATOR",
                                       simulation_run_id=self.run.simulation_run_id)
        inserted = sum(1 for o in result.outcomes if not o.duplicate)
        return inserted, {"sessions_opened": result.sessions_opened, "refreshes": result.refreshes,
                          "jobs": result.jobs, "late": sum(1 for o in result.outcomes if o.late)}

    def _close_sessions(self, user_ids: list[int]) -> None:
        if user_ids:
            self.db.execute(
                text("UPDATE app.user_sessions SET status = 'CLOSED', ended_at = last_interaction_at, "
                     "session_version = session_version + 1, updated_at = NOW() "
                     "WHERE status = 'ACTIVE' AND user_id = ANY(:u)"),
                {"u": list(user_ids)},
            )
            self.db.commit()

    def _future_positive(self, user_id: int) -> set[int]:
        rows = self.db.execute(text(SIM_ROWS_SQL + " AND i.user_id = :u AND i.rating >= 4"),
                               {"d": self.dataset_id, "u": user_id}).all()
        return {int(r[2]) for r in rows}

    # ------------------------------------------------------- scenario 1
    def bulk_interactions(self) -> tuple[int, dict]:
        target = int(self.run.requested_count or self.params.get("count", 5000))
        max_users = int(self.params.get("max_users", 200))
        batch_size = int(self.params.get("batch_size", 200))
        check_users = int(self.params.get("check_users", 20))
        holdout = set(_holdout_users(self.db, self.dataset_id))

        users = [u for (u,) in self.db.execute(
            text(f"SELECT DISTINCT s.user_id FROM ({SIM_ROWS_SQL}) s"), {"d": self.dataset_id}).all()
            if u not in holdout]
        self.rng.shuffle(users)
        plan: list[tuple[int, list]] = []
        planned = 0
        for user_id in users[:max_users]:
            if planned >= target:
                break
            rows = self.db.execute(text(SIM_ROWS_SQL + " AND i.user_id = :u ORDER BY i.occurred_at, i.interaction_id"),
                                   {"d": self.dataset_id, "u": user_id}).all()
            rows = rows[: target - planned]
            plan.append((user_id, rows))
            planned += len(rows)

        checked = plan[:check_users]
        before = {u: _top_ids(self.recs.recommend(u, as_of=rows[0][4], log=False)) for u, rows in checked if rows}

        started = time.perf_counter()
        totals = {"inserted": 0, "sessions_opened": 0, "refreshes": 0, "jobs": 0, "late": 0, "batches": 0}
        for user_id, rows in plan:
            for start in range(0, len(rows), batch_size):
                inserted, info = self._replay(user_id, rows[start:start + batch_size])
                totals["inserted"] += inserted
                totals["sessions_opened"] += info["sessions_opened"]
                totals["refreshes"] += info["refreshes"]
                totals["jobs"] += len(info["jobs"])
                totals["late"] += info["late"]
                totals["batches"] += 1
        elapsed = time.perf_counter() - started

        changes = []
        latencies = []
        for user_id, rows in checked:
            if not rows:
                continue
            t = time.perf_counter()
            after = _top_ids(self.recs.recommend(user_id, as_of=rows[-1][4] + timedelta(seconds=1), log=False))
            latencies.append((time.perf_counter() - t) * 1000)
            changes.append(1.0 - _jaccard(before[user_id], after))
        self._close_sessions([u for u, _ in plan])
        return totals["inserted"], {
            "users": len(plan),
            **totals,
            "elapsed_seconds": round(elapsed, 2),
            "throughput_per_second": round(totals["inserted"] / elapsed, 1) if elapsed > 0 else None,
            "checked_users": len(changes),
            "avg_top10_change": round(sum(changes) / len(changes), 4) if changes else None,
            "avg_recommend_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        }

    # ------------------------------------------------------- scenario 2
    def new_user(self) -> tuple[int, dict]:
        holdout = _holdout_users(self.db, self.dataset_id)
        if not holdout:
            raise ValueError("Dataset has no holdout users for the NEW_USER scenario")
        used = {int(p.get("source_user_id")) for (p,) in self.db.execute(text(
            "SELECT parameters FROM sim.simulation_runs WHERE scenario_type = 'NEW_USER' "
            "AND status = 'COMPLETED'")).all() if p and p.get("source_user_id")}
        source_user = int(self.params.get("source_user_id") or next((u for u in holdout if u not in used), holdout[0]))
        steps = int(self.run.requested_count or self.params.get("steps", 20))
        check_every = int(self.params.get("check_every", 5))
        rows = self.db.execute(
            text("SELECT i.interaction_id, i.user_id, i.movie_id, i.rating::float8, i.occurred_at "
                 "FROM ml.dataset_interactions di JOIN core.interactions i ON i.interaction_id = di.interaction_id "
                 "WHERE di.dataset_id = :d AND di.split_type = 'SIMULATION' AND i.user_id = :u "
                 "ORDER BY i.occurred_at, i.interaction_id"),
            {"d": self.dataset_id, "u": source_user},
        ).all()
        if not rows:
            raise ValueError(f"User {source_user} has no SIMULATION interactions")
        user = UserService(self.db).create_user(user_type="SIMULATOR",
                                                display_name=f"Simulated new user (script: ML {source_user})")
        self.params["source_user_id"] = source_user
        self.run.parameters = {**self.params, "created_user_id": user.user_id}
        self.db.commit()

        replay = rows[:steps]
        positives_all = {int(r[2]) for r in rows if r[3] >= 4}
        timeline = []

        def snapshot(step: int, as_of, info=None):
            rec = self.recs.recommend(user.user_id, as_of=as_of, log=False)
            ids = _top_ids(rec)
            replayed = {int(r[2]) for r in replay[:step]}
            timeline.append({
                "step": step, "strategy": rec["strategy"], "generation_id": rec["generation_id"],
                "weights": rec["weights"], "session_interactions": rec["session"]["interaction_count"],
                "session_refreshes": rec["session"]["refresh_count"],
                "future_positive_hits": len(set(ids) & (positives_all - replayed)),
                "top10": [item["movie"]["title"] for item in rec["items"]],
                **(info or {}),
            })

        snapshot(0, replay[0][4])
        inserted = 0
        for step in range(1, len(replay) + 1):
            count, info = self._replay(user.user_id, [replay[step - 1]], key_prefix=f"sim:{self.run.simulation_run_id}:")
            inserted += count
            if "REFRESH_USER" in info["jobs"]:
                # The background refresh (fold-in) is executed inline to observe the transition.
                self.recs.refresh_user(user.user_id, trigger="BACKGROUND")
                info["background_refresh"] = True
            if step % check_every == 0 or step == len(replay):
                snapshot(step, replay[step - 1][4] + timedelta(seconds=1),
                         {"background_refresh": info.get("background_refresh", False)})
        profile_rows = self.db.execute(
            text("SELECT p.status, COUNT(*) FROM app.user_genre_profiles p JOIN ml.pipeline_runs r "
                 "ON r.pipeline_run_id = p.pipeline_run_id AND r.is_active WHERE p.user_id = :u GROUP BY p.status"),
            {"u": user.user_id},
        ).all()
        self._close_sessions([user.user_id])
        return inserted, {
            "created_user_id": user.user_id,
            "source_user_id": source_user,
            "steps": len(replay),
            "profile_status_counts": {s: int(c) for s, c in profile_rows},
            "initial_strategy": timeline[0]["strategy"],
            "final_strategy": timeline[-1]["strategy"],
            "timeline": timeline,
        }

    # ------------------------------------------------------- scenario 3
    def existing_user_add_interaction(self) -> tuple[int, dict]:
        holdout = set(_holdout_users(self.db, self.dataset_id))
        user_id = self.params.get("user_id")
        if user_id is None:
            candidates = [u for (u,) in self.db.execute(
                text(f"SELECT DISTINCT s.user_id FROM ({SIM_ROWS_SQL}) s"), {"d": self.dataset_id}).all()
                if u not in holdout]
            user_id = self.rng.choice(sorted(candidates))
        user_id = int(user_id)
        count = int(self.run.requested_count or self.params.get("count", 1))
        rows = self.db.execute(text(SIM_ROWS_SQL + " AND i.user_id = :u ORDER BY i.occurred_at, i.interaction_id "
                                                   "LIMIT :n"),
                               {"d": self.dataset_id, "u": user_id, "n": count}).all()
        if not rows:
            raise ValueError(f"User {user_id} has no remaining SIMULATION interactions")
        as_of = rows[0][4]
        before = self.recs.recommend(user_id, as_of=as_of, variant=Variant.M4, log=False)
        inserted, info = self._replay(user_id, rows)
        after = self.recs.recommend(user_id, as_of=rows[-1][4] + timedelta(seconds=1), variant=Variant.M4,
                                    log=False)
        b_ids, a_ids = _top_ids(before), _top_ids(after)
        rank_before = {m: i + 1 for i, m in enumerate(b_ids)}
        moved = [
            {"title": item["movie"]["title"], "before": rank_before.get(item["movie"]["movie_id"]),
             "after": item["rank"], "reason": item["reason"]["type"]}
            for item in after["items"]
        ]
        self._close_sessions([user_id])
        added_movies = [self.recs.movie_summary(r[2]) for r in rows]
        return inserted, {
            "user_id": user_id,
            "added_interactions": [{"movie": m["title"], "genres": m["genres"], "rating": r[3]}
                                   for m, r in zip(added_movies, rows)],
            "session_before": {k: before["session"][k] for k in ("session_id", "session_version", "interaction_count")},
            "session_after": {k: after["session"][k] for k in ("session_id", "session_version", "interaction_count",
                                                                 "refresh_count")},
            "genre_interests_after": after["session"]["genre_interests"][:5],
            "weights_before": before["weights"],
            "weights_after": after["weights"],
            "top10_overlap": round(_jaccard(b_ids, a_ids), 4),
            "added_to_top10": [m["title"] for m in moved if m["before"] is None],
            "removed_from_top10": [self.recs.movie_summary(m)["title"] for m in b_ids if m not in set(a_ids)],
            "ranking_after": moved,
            "session_state_changed": after["session"]["session_version"] > before["session"]["session_version"]
            or after["session"]["interaction_count"] > before["session"]["interaction_count"],
            "ranking_changed": b_ids != a_ids,
            **info,
        }

    # ------------------------------------------------------- scenario 4
    def new_movie(self) -> tuple[int, dict]:
        ctx = self.recs.context()
        catalog = ctx.catalog
        genre_ids = self.params.get("genre_ids")
        if not genre_ids:
            reference = int(self.params.get("reference_movie_id", 2571))  # The Matrix
            pos = catalog.movie_index[reference]
            genre_ids = [int(catalog.genre_ids[g]) for g in catalog.movie_genres[pos].nonzero()[0]]
        title = self.params.get("title") or f"[SIM] New Movie #{self.run.simulation_run_id}"
        movie = MovieService(self.db).create_movie(title=title, release_year=int(self.params.get("release_year", 2003)),
                                                   genre_ids=genre_ids)
        self.run.parameters = {**self.params, "created_movie_id": movie.movie_id, "genre_ids": genre_ids}
        self.db.commit()
        features = MovieFeatureService(self.db).refresh_new_movie(movie.movie_id)

        # Users with strong long-term interest in the movie's genres.
        users = [int(u) for (u,) in self.db.execute(
            text("SELECT p.user_id FROM app.user_genre_profiles p WHERE p.pipeline_run_id = :p "
                 "AND p.genre_id = ANY(:g) AND p.status = 'INTERESTED' GROUP BY p.user_id "
                 "HAVING COUNT(*) = :n ORDER BY p.user_id LIMIT 200"),
            {"p": ctx.pipeline_run_id, "g": genre_ids, "n": len(genre_ids)}).all()]
        sample = self.rng.sample(users, min(len(users), int(self.params.get("check_users", 20))))
        ctx = self.recs.context()  # reloaded: includes the new movie
        user_state = UserStateService(self.db, ctx)
        in_candidates = 0
        for user_id in sample:
            uc = user_state.user_context(user_id)
            topic = topic_scores(uc.profile.smoothed, None, ctx.cfg.session.eta_long_term)
            positions = new_movie_candidates(ctx.catalog, ctx.catalog.mask_of(uc.excluded_ids), topic,
                                             ctx.cfg.ranking.new_movie_candidates)
            in_candidates += int(movie.movie_id in {int(ctx.catalog.movie_ids[p]) for p in positions})
        appearances, ranks = 0, []
        for user_id in sample:
            rec = self.recs.recommend(user_id, top_n=50, log=False)
            for item in rec["items"]:
                if item["movie"]["movie_id"] == movie.movie_id:
                    appearances += 1
                    ranks.append(item["rank"])
        self._close_sessions(sample)

        ratings = int(self.run.requested_count or self.params.get("ratings", 5))
        raters = self.rng.sample(users, min(len(users), ratings)) if users else []
        inserted = 0
        for user_id in raters:
            value = float(self.rng.choice([3, 4, 4, 5, 5]))
            result = self.processor.record(user_id, [InteractionInput(
                movie_id=movie.movie_id, event_type="RATING", rating=value,
                source_record_key=f"sim:{self.run.simulation_run_id}:movie:{movie.movie_id}:{user_id}")],
                source="SIMULATOR", simulation_run_id=self.run.simulation_run_id)
            inserted += sum(1 for o in result.outcomes if not o.duplicate)
        self._close_sessions(raters)
        stats = MovieFeatureService(self.db).refresh_stats([movie.movie_id])
        quality = self.db.execute(
            text("SELECT rating_count, rating_mean, bayesian_score, has_cf_factors, is_eligible "
                 "FROM app.movie_quality_stats WHERE pipeline_run_id = :p AND movie_id = :m"),
            {"p": ctx.pipeline_run_id, "m": movie.movie_id}).one()
        genres = self.db.execute(text("SELECT g.name FROM core.movie_genres mg JOIN core.genres g USING (genre_id) "
                                      "WHERE mg.movie_id = :m ORDER BY g.name"), {"m": movie.movie_id}).scalars()
        return inserted, {
            "movie_id": movie.movie_id,
            "title": title,
            "genres": list(genres),
            "content_neighbours": features["content_neighbours"],
            "has_cf_factors": bool(quality[3]),
            "checked_users": len(sample),
            "in_candidate_set": in_candidates,
            "appears_in_top50": appearances,
            "ranks": ranks,
            "simulated_ratings": inserted,
            "quality_after_ratings": {"rating_count": quality[0], "rating_mean": quality[1],
                                      "bayesian_score": round(float(quality[2]), 4), "is_eligible": quality[4]},
            **stats,
        }
