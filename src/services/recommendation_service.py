"""Online recommendation flow (section 5.2) and movie feature maintenance (6.4)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from datetime import datetime

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.recommendation.candidate_generation.scoring import topic_scores
from src.recommendation.config import Variant
from src.recommendation.features import bayesian_average, content_similarity_matrix, popularity_and_novelty
from src.recommendation.ranking.ranker import (
    EXPLORATION,
    NEW,
    PREFERENCE,
    RankCandidate,
    new_movie_candidates,
    rank,
)
from src.recommendation.session.refresh import should_refresh
from src.recommendation.session.state import adaptive_weights
from src.repositories.recommendation_repository import RecommendationRepository
from src.services.discovery_service import MOODS, DiscoveryService
from src.services.engine_context import EngineContext, engine_cache
from src.services.library_service import LibraryService
from src.services.notification_service import NotificationService
from src.services.session_service import SessionService, utcnow
from src.services.user_state_service import UserStateService


class RecommendationService:
    def __init__(self, db: Session):
        self.db = db
        self.repo = RecommendationRepository(db)

    def context(self) -> EngineContext:
        return engine_cache.get(self.db)

    # ------------------------------------------------------------ serving
    def recommend(
        self,
        user_id: int,
        *,
        top_n: int | None = None,
        variant: Variant = Variant.M4,
        as_of: datetime | None = None,
        log: bool = True,
        kids: bool = False,
        allowed: set[int] | None = None,
        supplement: list[int] | None = None,
        log_variant: str | None = None,
        with_flags: bool = False,
    ) -> dict:
        """Top-N for the current session of the user.

        kids: hide content unsuitable for a kids profile; allowed: restrict the
        candidates (context / mood); supplement: extra catalogue movies added as
        context candidates (scored with the same CF model and ranking).
        """
        started = time.perf_counter()
        ctx = self.context()
        cfg = ctx.cfg
        if top_n:
            cfg = replace(cfg, ranking=replace(cfg.ranking, top_n=int(top_n)))
        as_of = as_of or utcnow()
        catalog = ctx.catalog
        discovery = DiscoveryService(self.db)
        try:
            users = UserStateService(self.db, ctx)
            generation = users.ensure_generation(user_id)
            uc = users.user_context(user_id, generation)
            sessions = SessionService(self.db, ctx)
            session, created = sessions.get_or_open(user_id, as_of, generation, uc.exploration)
            state = sessions.load_state(session)

            candidates = [RankCandidate(r.movie_id, PREFERENCE, None, r.cf_score, r.base_score) for r in uc.preference]
            if variant.use_exploration:
                if variant.use_session_update:
                    candidates += [RankCandidate(r.movie_id, EXPLORATION, r.group, r.cf_score, r.base_score)
                                   for r in state.candidates]
                else:
                    candidates += [RankCandidate(r.movie_id, EXPLORATION, r.exploration_group, r.cf_score,
                                                 r.base_score) for r in uc.exploration]
                topic = topic_scores(uc.profile.smoothed,
                                     state.genre_scores if variant.use_session_update else None,
                                     cfg.session.eta_long_term)
                new_pos = new_movie_candidates(catalog, catalog.mask_of(uc.excluded_ids), topic,
                                               cfg.ranking.new_movie_candidates)
                if new_pos.size:
                    scorer = users.cf_scorer(generation)
                    candidates += [RankCandidate(int(catalog.movie_ids[p]), NEW, None, float(s), 0.0)
                                   for p, s in zip(new_pos, scorer(new_pos))]

            excluded = uc.excluded_ids | discovery.excluded_for_viewer(kids)
            if kids and allowed is None:
                # Kids profiles: the pools contain few kid-safe movies, so add the best ones.
                index = discovery.index
                kid_ids = {int(m) for m in index.ids[index.kid_safe & ~index.hidden]}
                supplement = (supplement or []) + discovery.top_quality_ids(kid_ids - excluded, 150, min_votes=30)
            if supplement:
                known = {c.movie_id for c in candidates}
                extra = [m for m in dict.fromkeys(supplement) if m not in known and m not in excluded]
                positions = catalog.positions(extra)
                keep = positions >= 0
                if keep.any():
                    scorer = users.cf_scorer(generation)
                    scores = scorer(positions[keep])
                    candidates += [RankCandidate(int(m), EXPLORATION, "CONTEXT", float(sc), 0.0)
                                   for m, sc in zip(np.asarray(extra)[keep], scores)]
            if allowed is not None:
                candidates = [c for c in candidates if c.movie_id in allowed]

            neighbours = {}
            if variant.use_adaptive_ranking and state.events:
                neighbours = self.repo.neighbours(ctx.pipeline_run_id, [e.movie_id for e in state.events])
            ranking = rank(
                candidates, catalog=catalog, profile=uc.profile, session=state, neighbours=neighbours,
                excluded_ids=excluded, as_of=as_of, variant=variant, cfg=cfg,
                cold_start=generation.strategy == "COLD_START",
            )
            latency_ms = (time.perf_counter() - started) * 1000
            previous = self._previous_items(user_id) if log else set()
            request_id = self._log(user_id, session, generation, log_variant or variant.value,
                                   cfg.ranking.top_n, ranking, latency_ms) if log else None
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

        flags = LibraryService(self.db).flags(user_id, [it.movie_id for it in ranking.items]) if with_flags else None
        items = []
        for item in ranking.items:
            pos = discovery.index.pos.get(item.movie_id)
            movie = discovery.card(pos, flags) if pos is not None else self.movie_summary(item.movie_id)
            reason = dict(item.reason)
            if "movie_id" in reason:
                ref = discovery.index.pos.get(reason["movie_id"])
                reason["title"] = discovery.index.display[ref] if ref is not None else None
            items.append({
                "rank": item.rank,
                "movie": movie,
                "score": round(item.score, 4),
                "pool_type": item.pool_type,
                "exploration_group": item.group,
                "components": item.components,
                "reason": reason,
                "is_new_since_last": bool(previous) and item.movie_id not in previous,
            })
        return {
            "user_id": user_id,
            "request_id": request_id,
            "variant": variant.value,
            "pipeline_run_id": ctx.pipeline_run_id,
            "generation_id": generation.generation_id,
            "strategy": generation.strategy,
            "weights": {"alpha": round(ranking.alpha, 4), "beta": round(ranking.beta, 4),
                        "gamma": round(ranking.gamma, 4)},
            "candidate_count": ranking.candidate_count,
            "session": self._session_summary(session, state, catalog, created),
            "items": items,
            "latency_ms": round(latency_ms, 2),
            "generated_at": as_of.isoformat(),
        }

    # ------------------------------------------------- context & discovery
    def recommend_mood(self, user_id: int, mood: str, *, kids: bool = False, top_n: int = 12) -> dict:
        """Context-aware list: restrict to the genres of a mood, rank with the usual M4 model."""
        if mood not in MOODS:
            raise KeyError(mood)
        discovery = DiscoveryService(self.db)
        spec = MOODS[mood]
        allowed = discovery.mood_allowed(mood, kids)
        supplement = discovery.top_quality_ids(allowed, 200)
        result = self.recommend(user_id, top_n=top_n, kids=kids or bool(spec.get("kids")), allowed=allowed,
                                supplement=supplement, log_variant="MOOD", with_flags=True)
        result["mood"] = {"key": mood, "label": spec["label"], "description": spec["description"],
                          "genres": sorted(spec["genres"])}
        return result

    def surprise(self, user_id: int | None, *, kids: bool = False, seed: int | None = None) -> dict:
        """One high-quality movie picked at random, weighted by the user's predicted taste."""
        discovery = DiscoveryService(self.db)
        index = discovery.index
        rng = random.Random(seed)
        excluded = discovery.excluded_for_viewer(kids)
        mask = (index.rating_count >= 100) & (np.nan_to_num(index.quality, nan=0) >= 3.9) & ~index.hidden
        if kids:
            mask &= index.kid_safe
        pool = {int(m) for m in index.ids[mask]} - excluded
        weights: dict[int, float] = {}
        reason = "Một bộ phim chất lượng cao được chọn ngẫu nhiên"
        ctx = engine_cache.get(self.db, required=False)
        if user_id is not None and ctx is not None:
            users = UserStateService(self.db, ctx)
            generation = users.ensure_generation(user_id)
            uc = users.user_context(user_id, generation)
            pool -= uc.excluded_ids
            rows = {r.movie_id: r.cf_score for r in uc.preference[:300] + uc.exploration}
            personal = {m: score for m, score in rows.items() if m in pool}
            if personal:
                top = max(personal.values())
                weights = {m: float(np.exp(2.0 * (score - top))) for m, score in personal.items()}
                reason = "Ngẫu nhiên trong số những phim bạn có khả năng thích"
            self.db.commit()
        if not weights:
            weights = {m: 1.0 for m in pool}
        if not weights:
            raise KeyError("no candidate")
        movies = list(weights)
        choice = rng.choices(movies, weights=[weights[m] for m in movies], k=1)[0]
        flags = LibraryService(self.db).flags(user_id, [choice]) if user_id else None
        return {"movie": discovery.card(index.pos[choice], flags, detail=True), "reason": reason,
                "pool_size": len(movies)}

    def because_you_liked(self, user_id: int, *, kids: bool = False, rows: int = 3, per_row: int = 12) -> list[dict]:
        """Rows of item-based neighbours of the movies the user liked most recently."""
        ctx = self.context()
        discovery = DiscoveryService(self.db)
        users = UserStateService(self.db, ctx)
        visible = users.repo.visible_interactions(user_id, ctx.dataset_id)
        excluded = users.excluded_ids(visible) | discovery.excluded_for_viewer(kids)
        seeds: list[int] = []
        for item in reversed(visible):
            positive = item.event_type == "LIKE" or (item.event_type == "RATING" and (item.rating or 0) >= 4)
            if positive and item.movie_id not in seeds:
                seeds.append(item.movie_id)
            if len(seeds) >= 8:
                break
        neighbours = self.repo.neighbours(ctx.pipeline_run_id, seeds)
        result, used = [], set()
        for seed in seeds:
            if seed not in neighbours or seed not in discovery.index.pos:
                continue
            ids, sims, _ = neighbours[seed]
            order = np.argsort(-sims, kind="stable")
            picks = [int(ids[i]) for i in order if int(ids[i]) not in excluded and int(ids[i]) not in used]
            picks = [m for m in picks if m in discovery.index.pos][:per_row]
            if len(picks) < 4:
                continue
            used.update(picks)
            result.append({"seed": discovery.card(discovery.index.pos[seed]),
                           "items": discovery.cards_for_ids(picks, user_id)})
            if len(result) >= rows:
                break
        return result

    def movie_summary(self, movie_id: int) -> dict:
        catalog = self.context().catalog
        pos = catalog.movie_index.get(int(movie_id))
        if pos is None:
            return {"movie_id": int(movie_id), "title": None, "release_year": None, "genres": []}
        year = catalog.release_years[pos]
        return {
            "movie_id": int(movie_id),
            "title": catalog.titles[pos],
            "release_year": None if np.isnan(year) else int(year),
            "genres": catalog.genre_names_of(pos),
            "quality": round(float(catalog.quality[pos]), 3),
            "rating_count": int(catalog.rating_count[pos]),
        }

    @staticmethod
    def _session_summary(session, state, catalog, created: bool) -> dict:
        order = np.argsort(-np.abs(state.genre_scores))
        genres = [
            {"genre": catalog.genre_names[g], "interest": round(float(state.genre_scores[g]), 4),
             "interactions": int(state.genre_counts[g])}
            for g in order if state.genre_counts[g] > 0
        ]
        return {
            "session_id": session.session_id,
            "session_version": session.session_version,
            "status": session.status,
            "created": created,
            "started_at": session.started_at.isoformat(),
            "last_interaction_at": session.last_interaction_at.isoformat(),
            "interaction_count": session.interaction_count,
            "positive_count": session.positive_count,
            "refresh_count": session.refresh_count,
            "genre_interests": genres,
            "exploration_pool_size": len(state.candidates),
            "session_added_candidates": sum(1 for c in state.candidates if c.origin == "REFRESH"),
        }

    def _previous_items(self, user_id: int) -> set[int]:
        return set(self.db.execute(
            text(
                """
                SELECT movie_id FROM app.recommendation_log_items
                WHERE request_id = (SELECT MAX(request_id) FROM app.recommendation_logs WHERE user_id = :u)
                """
            ),
            {"u": user_id},
        ).scalars())

    def _log(self, user_id, session, generation, variant, top_k, ranking, latency_ms) -> int:
        request_id = self.db.execute(
            text(
                """
                INSERT INTO app.recommendation_logs (user_id, session_id, pipeline_run_id, generation_id,
                    session_version, variant, top_k, candidate_count, latency_ms)
                VALUES (:u, :s, :p, :g, :v, :var, :k, :c, :l) RETURNING request_id
                """
            ),
            {"u": user_id, "s": session.session_id, "p": session.pipeline_run_id, "g": generation.generation_id,
             "v": session.session_version, "var": str(variant)[:10], "k": top_k,
             "c": ranking.candidate_count, "l": latency_ms},
        ).scalar_one()
        if ranking.items:
            self.db.execute(
                text(
                    """
                    INSERT INTO app.recommendation_log_items (request_id, rank, movie_id, final_score,
                        pool_type, exploration_group, components)
                    VALUES (:r, :rank, :m, :score, :pool, :grp, CAST(:comp AS jsonb))
                    """
                ),
                [{"r": request_id, "rank": it.rank, "m": it.movie_id, "score": it.score,
                  "pool": it.pool_type, "grp": it.group, "comp": json.dumps(it.components)}
                 for it in ranking.items],
            )
        return int(request_id)

    # ------------------------------------------------------- session views
    def session_overview(self, user_id: int) -> dict | None:
        ctx = self.context()
        sessions = SessionService(self.db, ctx)
        session = sessions.active_session(user_id) or sessions.latest_session(user_id)
        if session is None:
            return None
        state = sessions.load_state(session)
        summary = self._session_summary(session, state, ctx.catalog, False)
        discovery = DiscoveryService(self.db)

        def card(movie_id: int) -> dict:
            pos = discovery.index.pos.get(int(movie_id))
            return discovery.card(pos) if pos is not None else self.movie_summary(movie_id)

        summary["events"] = [
            {"movie": card(e.movie_id), "signal": e.signal, "occurred_at": e.occurred_at.isoformat()}
            for e in state.events
        ]
        summary["exploration_pool"] = [
            {"movie_id": c.movie_id, "group": c.group, "origin": c.origin,
             "current_score": round(c.current_score, 4)}
            for c in state.candidates[:50]
        ]
        summary["exploration_groups"] = {}
        for c in state.candidates:
            summary["exploration_groups"][c.group] = summary["exploration_groups"].get(c.group, 0) + 1

        # Parameters of this user's ranking (shown only on the statistics page).
        cfg = ctx.cfg
        n_events = len(state.events)
        alpha, beta = adaptive_weights(n_events, cfg.ranking.rho, cfg.ranking.alpha_floor) if n_events else (1.0, 0.0)
        summary["weights"] = {"alpha": round(alpha, 4), "beta": round(beta, 4), "gamma": cfg.ranking.gamma}
        decision = should_refresh(state, cfg)
        summary["refresh"] = {
            "positives_since_refresh": state.positives_since_refresh,
            "min_positive": cfg.session.refresh_min_positive,
            "max_change": round(decision.max_change, 4),
            "min_change": cfg.session.refresh_min_change,
            "would_trigger": decision.triggered,
        }
        summary["parameters"] = {
            "rho": cfg.ranking.rho, "alpha_floor": cfg.ranking.alpha_floor, "gamma": cfg.ranking.gamma,
            "exploration_slots": cfg.ranking.exploration_slots, "top_n": cfg.ranking.top_n,
            "ema_beta": cfg.session.ema_beta, "eta_long_term": cfg.session.eta_long_term,
            "decay_half_life_minutes": cfg.session.decay_half_life_minutes,
            "timeout_minutes": cfg.session.timeout_minutes,
        }
        repo = self.repo
        generation = repo.current_generation(ctx.pipeline_run_id, user_id)
        visible, ratings = repo.visible_counts(user_id, ctx.dataset_id)
        summary["generation"] = None if generation is None else {
            "generation_id": generation.generation_id, "strategy": generation.strategy,
            "trigger_type": generation.trigger_type, "created_at": generation.created_at.isoformat(),
            "preference_count": generation.preference_count, "exploration_count": generation.exploration_count,
            "visible_interaction_count": generation.visible_interaction_count,
        }
        summary["long_term"] = {
            "visible_interactions": visible, "ratings": ratings,
            "since_generation": visible - (generation.visible_interaction_count if generation else 0),
            "refresh_every": cfg.background.refresh_every_interactions,
            "fold_in_min_ratings": cfg.background.fold_in_min_ratings,
        }
        return summary

    def close_session(self, user_id: int) -> bool:
        ctx = self.context()
        sessions = SessionService(self.db, ctx)
        session = sessions.active_session(user_id)
        if session is None:
            return False
        sessions.close(session)
        self.db.commit()
        return True

    # --------------------------------------------------------- background
    def refresh_user(self, user_id: int, trigger: str = "BACKGROUND") -> dict:
        ctx = self.context()
        try:
            users = UserStateService(self.db, ctx)
            previous = users.repo.current_generation(ctx.pipeline_run_id, user_id)
            previous_strategy = previous.strategy if previous is not None else None
            generation = users.build_generation(user_id, trigger)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        if previous_strategy == "COLD_START" and generation.strategy != "COLD_START":
            NotificationService(self.db).notify_personalized(user_id)
        return {"user_id": user_id, "generation_id": generation.generation_id, "strategy": generation.strategy,
                "preference": generation.preference_count, "exploration": generation.exploration_count}


class MovieFeatureService:
    """Keeps catalog features of new movies up to date without retraining."""

    def __init__(self, db: Session):
        self.db = db

    def refresh_new_movie(self, movie_id: int) -> dict:
        engine_cache.invalidate()
        ctx = engine_cache.get(self.db)
        catalog, cfg = ctx.catalog, ctx.cfg
        pos = catalog.movie_index.get(int(movie_id))
        if pos is None:
            raise ValueError(f"Movie {movie_id} does not exist")
        sims = content_similarity_matrix(
            catalog.movie_genres[[pos]], catalog.release_years[[pos]],
            catalog.movie_genres, catalog.release_years, cfg.similarity.content_year_scale,
        )[0]
        sims[pos] = 0.0
        order = np.argsort(-(sims + catalog.popularity * 1e-4), kind="stable")[: cfg.similarity.top_k]
        order = [int(o) for o in order if sims[o] > 0]
        rows = []
        for rank_no, other in enumerate(order, start=1):
            other_id = int(catalog.movie_ids[other])
            rows.append({"p": ctx.pipeline_run_id, "a": int(movie_id), "b": other_id, "s": float(sims[other]), "r": rank_no})
            rows.append({"p": ctx.pipeline_run_id, "a": other_id, "b": int(movie_id), "s": float(sims[other]),
                         "r": cfg.similarity.top_k + 1})
        if rows:
            self.db.execute(
                text(
                    """
                    INSERT INTO app.movie_similarities (pipeline_run_id, movie_id, similar_movie_id,
                        similarity_type, similarity, rank)
                    VALUES (:p, :a, :b, 'CONTENT', :s, :r)
                    ON CONFLICT (pipeline_run_id, movie_id, similarity_type, similar_movie_id)
                    DO UPDATE SET similarity = EXCLUDED.similarity
                    """
                ),
                rows,
            )
        stats = self.refresh_stats([int(movie_id)], commit=False)
        self.db.commit()
        engine_cache.invalidate()
        notified = NotificationService(self.db).notify_new_movie(int(movie_id))
        return {"movie_id": int(movie_id), "content_neighbours": len(order), "notified_users": notified, **stats}

    def refresh_stats(self, movie_ids: list[int], commit: bool = True) -> dict:
        ctx = engine_cache.get(self.db)
        catalog, cfg = ctx.catalog, ctx.cfg
        stats = self.db.execute(text("SELECT stats FROM ml.pipeline_runs WHERE pipeline_run_id = :p"),
                                {"p": ctx.pipeline_run_id}).scalar_one() or {}
        rows = self.db.execute(
            text(
                """
                SELECT i.movie_id, COUNT(*), AVG(i.rating::float8)
                FROM core.interactions i
                WHERE i.movie_id = ANY(:ids) AND i.event_type = 'RATING'
                  AND (i.source <> 'MOVIELENS' OR EXISTS (
                        SELECT 1 FROM ml.dataset_interactions di
                        WHERE di.dataset_id = :d AND di.interaction_id = i.interaction_id
                          AND di.split_type IN ('TRAIN', 'VALIDATION')))
                GROUP BY i.movie_id
                """
            ),
            {"ids": [int(m) for m in movie_ids], "d": ctx.dataset_id},
        ).all()
        found = {int(m): (int(c), float(a)) for m, c, a in rows}
        model = ctx.model
        updated = 0
        for movie_id in movie_ids:
            count, mean = found.get(int(movie_id), (0, None))
            quality = float(bayesian_average([count], [np.nan if mean is None else mean],
                                             catalog.global_mean, cfg.quality.bayes_m)[0])
            popularity, novelty = popularity_and_novelty(
                np.array([count]), int(stats.get("n_users", 6040)), float(stats.get("max_rating_count", 1)))
            item = model.item_index.get(int(movie_id)) if model is not None else None
            cf_baseline = None if item is None else float(model.global_mean + model.item_bias[item])
            eligible = count >= cfg.quality.min_ratings_eligible and quality >= cfg.quality.min_quality_eligible
            self.db.execute(
                text(
                    """
                    INSERT INTO app.movie_quality_stats (pipeline_run_id, movie_id, rating_count, rating_mean,
                        bayesian_score, popularity, novelty, cf_baseline, has_cf_factors, is_eligible, updated_at)
                    VALUES (:p, :m, :c, :mean, :q, :pop, :nov, :cfb, :hcf, :el, NOW())
                    ON CONFLICT (pipeline_run_id, movie_id) DO UPDATE SET
                        rating_count = EXCLUDED.rating_count, rating_mean = EXCLUDED.rating_mean,
                        bayesian_score = EXCLUDED.bayesian_score, popularity = EXCLUDED.popularity,
                        novelty = EXCLUDED.novelty, cf_baseline = EXCLUDED.cf_baseline,
                        has_cf_factors = EXCLUDED.has_cf_factors, is_eligible = EXCLUDED.is_eligible,
                        updated_at = NOW()
                    """
                ),
                {"p": ctx.pipeline_run_id, "m": int(movie_id), "c": count, "mean": mean, "q": quality,
                 "pop": float(popularity[0]), "nov": float(novelty[0]), "cfb": cf_baseline,
                 "hcf": item is not None, "el": bool(eligible)},
            )
            updated += 1
        if commit:
            self.db.commit()
            engine_cache.invalidate()
        return {"stats_updated": updated}
