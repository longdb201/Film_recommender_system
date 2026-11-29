"""Long-term user state: genre profile and candidate generations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from src.models.recommendation import CandidateGeneration
from src.recommendation.candidate_generation.generator import (
    CF,
    COLD_START,
    FOLD_IN,
    CFScorer,
    build_generation,
)
from src.recommendation.profiles import STATUS_CODES, GenreProfile, compute_profile
from src.recommendation.signals import EXCLUDING_EVENTS, long_term_signal
from src.recommendation.pipeline import persistence
from src.repositories.recommendation_repository import (
    CandidateRow,
    RecommendationRepository,
    VisibleInteraction,
)
from src.services.engine_context import EngineContext


@dataclass
class UserContext:
    user_id: int
    generation: CandidateGeneration
    preference: list[CandidateRow]
    exploration: list[CandidateRow]
    profile: GenreProfile
    excluded_ids: set[int]
    visible: list[VisibleInteraction]

    @property
    def preference_ids(self) -> set[int]:
        return {row.movie_id for row in self.preference}


class UserStateService:
    def __init__(self, db: Session, ctx: EngineContext):
        self.db = db
        self.ctx = ctx
        self.repo = RecommendationRepository(db)

    # --------------------------------------------------------------- profile
    def compute_profile(self, visible: list[VisibleInteraction], onboarding_ids: list[int]) -> GenreProfile:
        catalog, cfg = self.ctx.catalog, self.ctx.cfg
        rows, signals = [], []
        for item in visible:
            pos = catalog.movie_index.get(item.movie_id)
            if pos is None:
                continue
            rows.append(catalog.movie_genres[pos])
            signals.append(long_term_signal(item.event_type, item.rating, cfg.signals))
        genre_rows = np.array(rows, dtype=bool).reshape(-1, catalog.n_genres)
        onboarding = None
        if onboarding_ids:
            onboarding = np.zeros(catalog.n_genres, dtype=bool)
            for genre_id in onboarding_ids:
                if genre_id in catalog.genre_index:
                    onboarding[catalog.genre_index[genre_id]] = True
        return compute_profile(genre_rows, np.array(signals), catalog.genre_baseline, cfg.profile, onboarding)

    def stored_profile(self, user_id: int) -> GenreProfile | None:
        rows = self.repo.profile_rows(self.ctx.pipeline_run_id, user_id)
        if not rows:
            return None
        catalog = self.ctx.catalog
        profile = GenreProfile.empty(catalog.genre_baseline)
        for genre_id, raw, pref, count, conf, status in rows:
            g = catalog.genre_index.get(int(genre_id))
            if g is None:
                continue
            profile.raw[g] = np.nan if raw is None else raw
            profile.smoothed[g] = pref
            profile.counts[g] = count
            profile.confidence[g] = conf
            profile.status[g] = STATUS_CODES[status]
        return profile

    def onboarding_mask(self, onboarding_ids: list[int]) -> np.ndarray | None:
        if not onboarding_ids:
            return None
        mask = np.zeros(self.ctx.catalog.n_genres, dtype=bool)
        for genre_id in onboarding_ids:
            g = self.ctx.catalog.genre_index.get(int(genre_id))
            if g is not None:
                mask[g] = True
        return mask

    # ------------------------------------------------------------ generation
    def excluded_ids(self, visible: list[VisibleInteraction]) -> set[int]:
        return {item.movie_id for item in visible if item.event_type in EXCLUDING_EVENTS}

    def choose_strategy(self, user_id: int, visible: list[VisibleInteraction]) -> tuple[str, float | None, np.ndarray | None]:
        model = self.ctx.model
        bg = self.ctx.cfg.background
        ratings = [(v.movie_id, v.rating) for v in visible if v.event_type == "RATING"]
        has_online_ratings = any(v.event_type == "RATING" and v.source != "MOVIELENS" for v in visible)
        trained = model.user_vector(user_id) if model is not None else None
        if model is not None and len(ratings) >= bg.fold_in_min_ratings and (has_online_ratings or trained is None):
            bias, factors = model.fold_in([m for m, _ in ratings], [r for _, r in ratings])
            return FOLD_IN, bias, factors
        if trained is not None:
            return CF, trained[0], trained[1]
        return COLD_START, None, None

    def build_generation(self, user_id: int, trigger: str) -> CandidateGeneration:
        """Recompute profile + pools for one user (no model retraining)."""
        ctx, catalog = self.ctx, self.ctx.catalog
        visible = self.repo.visible_interactions(user_id, ctx.dataset_id)
        onboarding_ids = self.repo.onboarding_genres(user_id)
        profile = self.compute_profile(visible, onboarding_ids)
        persistence.write_profile(self.db, ctx.pipeline_run_id, user_id, catalog.genre_ids, profile)

        strategy, bias, factors = self.choose_strategy(user_id, visible)
        excluded = catalog.mask_of(self.excluded_ids(visible))
        generation = build_generation(
            catalog=catalog, model=ctx.model, profile=profile, excluded=excluded, cfg=ctx.cfg,
            strategy=strategy, user_bias=bias, user_factors=factors,
            onboarding=self.onboarding_mask(onboarding_ids),
        )
        rating_count = sum(1 for v in visible if v.event_type == "RATING")
        [generation_id] = persistence.write_generations(
            self.db, ctx.pipeline_run_id, catalog, [(user_id, generation, len(visible), rating_count)], trigger
        )
        persistence.prune_generations(self.db, ctx.pipeline_run_id, user_id,
                                      ctx.cfg.background.keep_generations_per_user)
        self.db.flush()
        return self.db.get(CandidateGeneration, generation_id)

    def ensure_generation(self, user_id: int) -> CandidateGeneration:
        generation = self.repo.current_generation(self.ctx.pipeline_run_id, user_id)
        if generation is None:
            generation = self.build_generation(user_id, "ON_DEMAND")
        return generation

    def cf_scorer(self, generation: CandidateGeneration) -> CFScorer:
        factors = None if generation.user_factors is None else np.asarray(generation.user_factors, dtype=np.float64)
        return CFScorer(self.ctx.catalog, self.ctx.model, generation.user_bias, factors)

    def user_context(self, user_id: int, generation: CandidateGeneration | None = None) -> UserContext:
        generation = generation or self.ensure_generation(user_id)
        rows = self.repo.generation_candidates(generation.generation_id)
        visible = self.repo.visible_interactions(user_id, self.ctx.dataset_id)
        profile = self.stored_profile(user_id)
        if profile is None:
            profile = self.compute_profile(visible, self.repo.onboarding_genres(user_id))
        return UserContext(
            user_id=user_id,
            generation=generation,
            preference=[r for r in rows if r.pool_type == "PREFERENCE"],
            exploration=[r for r in rows if r.pool_type == "EXPLORATION"],
            profile=profile,
            excluded_ids=self.excluded_ids(visible),
            visible=visible,
        )
