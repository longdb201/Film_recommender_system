"""Build one user's candidate generation (Preference + Exploration pools).

Shared by the offline pipeline (all users), the background refresh job
(one user, fold-in) and on-demand generation for brand-new users.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.recommendation.candidate_generation.pools import (
    Pool,
    cold_start_pool,
    exploration_pool,
    preference_pool,
)
from src.recommendation.catalog import Catalog
from src.recommendation.collaborative_filtering.mf import MFModel
from src.recommendation.config import RecommenderConfig
from src.recommendation.profiles import GenreProfile

CF, FOLD_IN, COLD_START = "CF", "FOLD_IN", "COLD_START"


@dataclass
class UserGeneration:
    strategy: str
    preference: Pool
    exploration: Pool
    preference_cf: np.ndarray
    exploration_cf: np.ndarray
    user_bias: float | None
    user_factors: np.ndarray | None


class CFScorer:
    """Predicted rating r_hat(u, i) for any catalog movie.

    Movies with latent factors: mu + b_u + b_i + q_i^T p_u.
    Movies without factors (added after training): Q(i) + b_u (fallback).
    """

    def __init__(
        self,
        catalog: Catalog,
        model: MFModel | None,
        user_bias: float | None,
        user_factors: np.ndarray | None,
    ):
        self.catalog = catalog
        self.user_bias = float(user_bias or 0.0)
        fallback = catalog.quality + self.user_bias
        if model is None:
            baseline = np.where(np.isfinite(catalog.cf_baseline), catalog.cf_baseline, np.nan)
            self.scores = np.where(np.isfinite(baseline), baseline + self.user_bias, fallback)
            return
        scores = np.full(catalog.n_movies, np.nan)
        item_pos = catalog.positions(model.item_ids)
        valid = item_pos >= 0
        if user_factors is None:
            values = model.baseline_items(self.user_bias)
        else:
            values = model.score_items(self.user_bias, np.asarray(user_factors, dtype=np.float64))
        scores[item_pos[valid]] = values[valid]
        self.cf_mask = np.isfinite(scores)
        self.scores = np.where(self.cf_mask, scores, fallback)

    def __call__(self, positions: np.ndarray) -> np.ndarray:
        return self.scores[np.asarray(positions, dtype=np.int64)]

    def predicted_with_factors(self) -> np.ndarray:
        """Predictions where real factors exist, NaN elsewhere (for the Preference Pool)."""
        mask = getattr(self, "cf_mask", np.isfinite(self.catalog.cf_baseline))
        return np.where(mask & self.catalog.has_cf, self.scores, np.nan)


def build_generation(
    *,
    catalog: Catalog,
    model: MFModel | None,
    profile: GenreProfile,
    excluded: np.ndarray,
    cfg: RecommenderConfig,
    strategy: str,
    user_bias: float | None = None,
    user_factors: np.ndarray | None = None,
    onboarding: np.ndarray | None = None,
) -> UserGeneration:
    if strategy == COLD_START:
        scorer = CFScorer(catalog, model, 0.0, None)
        pref = cold_start_pool(catalog, excluded, cfg, onboarding)
        user_bias, user_factors = None, None
    else:
        if user_factors is None:
            raise ValueError(f"Strategy {strategy} requires user factors")
        scorer = CFScorer(catalog, model, user_bias, user_factors)
        pref = preference_pool(scorer.predicted_with_factors(), excluded, catalog, cfg)

    exploration_excluded = excluded.copy()
    exploration_excluded[pref.positions] = True
    expl = exploration_pool(profile, catalog, exploration_excluded, cfg)
    preference_cf = scorer(pref.positions)
    exploration_cf = scorer(expl.positions)
    if strategy == COLD_START and onboarding is not None and onboarding.any():
        # Declared genres also shift the S_P input of a brand-new user (rating units).
        boost = cfg.pools.onboarding_rating_boost
        preference_cf = preference_cf + boost * catalog.movie_genres[pref.positions][:, onboarding].any(axis=1)
        exploration_cf = exploration_cf + boost * catalog.movie_genres[expl.positions][:, onboarding].any(axis=1)
    return UserGeneration(
        strategy=strategy,
        preference=pref,
        exploration=expl,
        preference_cf=preference_cf,
        exploration_cf=exploration_cf,
        user_bias=user_bias,
        user_factors=None if user_factors is None else np.asarray(user_factors, dtype=np.float64),
    )
