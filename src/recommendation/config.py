"""All tunable parameters of the Two-Pool Session-aware Hybrid recommender.

Every value is backed by the parameter study on the VALIDATION protocol
(description.md section 7.7; Admin -> "Thực nghiệm tham số"; studies 56 and 57
in ml.model_runs). Values changed by the study keep the original value in a
comment. They are stored in ml.pipeline_runs.parameters for every pipeline run.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class SignalConfig:
    # Session signal E(r): +1 if r >= positive_threshold, -1 if r <= negative_threshold.
    positive_threshold: float = 3.5
    negative_threshold: float = 1.5     # was 2.5: only 1-star is a negative session signal (study round 1)
    # Implicit events. Long-term uses f(.), session uses E(.).
    like_signal: float = 1.0
    dislike_signal: float = -1.0
    view_long_term: float = 0.25
    click_long_term: float = 0.10
    view_session: float = 1.0           # was 0.5: a VIEW drives the session like a like (study round 1)
    click_session: float = 0.25         # no CLICK data: kept below VIEW (upper bound from the VIEW study)


@dataclass(frozen=True)
class ProfileConfig:
    smoothing_k: float = 5.0            # k in Bayesian smoothing of P_u(g)
    min_known_interactions: int = 3     # below this a genre is UNKNOWN
    interested_threshold: float = 0.35  # smoothed P >= this -> INTERESTED
    disinterested_threshold: float = 0.10  # smoothed P < this -> DISINTERESTED
    onboarding_pseudo_count: int = 3    # pseudo-observations (+1) per declared genre


@dataclass(frozen=True)
class QualityConfig:
    bayes_m: float = 50.0               # m in the Bayesian average Q(i)
    min_ratings_eligible: int = 20      # quality gate for exploration
    min_quality_eligible: float = 3.5   # quality gate for exploration


@dataclass(frozen=True)
class CFConfig:
    factors: int = 64
    iterations: int = 20
    reg: float = 0.10                   # weighted-lambda regularisation of factors (tuned on VALIDATION)
    bias_reg_user: float = 2.0          # was 10: VALIDATION RMSE -0.0016, NDCG unchanged (study round 2)
    bias_reg_item: float = 15.0
    init_std: float = 0.1
    seed: int = 42
    early_stopping: bool = True         # pick #iterations on VALIDATION
    refit_on_validation: bool = True    # final fit on TRAIN + VALIDATION
    min_item_ratings: int = 10          # items below this never enter the Preference Pool


@dataclass(frozen=True)
class SimilarityConfig:
    top_k: int = 50
    shrinkage: float = 25.0             # sim * n_common / (n_common + shrinkage)
    min_common: int = 3
    content_year_scale: float = 2.0     # exp(-|year_i - year_j| / scale); was 10 (study round 1)
    content_weight: float = 0.25        # down-weight of CONTENT vs ITEM_CF in session score; was 0.5


@dataclass(frozen=True)
class PoolConfig:
    preference_size: int = 800
    exploration_size: int = 400         # was 200 (study round 1)
    unexplored_ratio: float = 0.4
    adjacent_ratio: float = 0.4
    distant_ratio: float = 0.2
    # Score_E(u,i) = a*Q(i) + b*T(u,i) + c*N(u,i) (components min-max normalised)
    weight_quality: float = 0.5
    weight_topic: float = 0.3
    weight_novelty: float = 0.2
    adjacent_threshold: float = 0.08    # max Jaccard to an interested genre
    distant_threshold: float = 0.04     # below this a genre is distant
    fallback_unexplored_genres: int = 3
    # Cold start: base = w*Q + (1-w)*Popularity (+ boost for onboarding genres)
    cold_start_quality_weight: float = 0.2  # was 0.6: popularity matters more for new users
    onboarding_boost: float = 0.3       # pool selection (normalised score units)
    onboarding_rating_boost: float = 0.5  # cold-start S_P input (rating units)


@dataclass(frozen=True)
class SessionConfig:
    timeout_minutes: float = 60.0
    ema_beta: float = 0.7               # S_t = beta*S_{t-1} + (1-beta)*E(r)
    eta_long_term: float = 0.3          # TopicScore = eta*P~ + (1-eta)*S_t
    refresh_min_positive: int = 2
    refresh_min_change: float = 0.25    # max_g |S_t(g) - S_ref(g)|
    max_replacements: int = 30
    hot_genres: int = 3
    protected_group_floor: float = 0.5  # keep >= 50% of initial UNEXPLORED / DISTANT
    decay_half_life_minutes: float = 30.0
    max_future_skew_minutes: float = 5.0

    @property
    def decay_lambda_per_minute(self) -> float:
        return math.log(2.0) / self.decay_half_life_minutes


@dataclass(frozen=True)
class RankingConfig:
    top_n: int = 10
    rho: float = 1.0                    # was 0.1: trust the session after a few events (study round 1)
    gamma: float = 0.1                  # was 0.15 (study round 2)
    alpha_floor: float = 0.1            # was 0.3 (study round 2)
    epsilon: float = 1e-6
    exploration_slots: int = 2          # minimum exploration items in Top-N (M2+)
    new_movie_slots: int = 1            # of which reserved for movies without CF factors
    new_movie_candidates: int = 5       # cold-start movies injected per request; was 20


@dataclass(frozen=True)
class BackgroundConfig:
    fold_in_min_ratings: int = 5        # cold-start -> personalised transition
    refresh_every_interactions: int = 20
    keep_generations_per_user: int = 2


@dataclass(frozen=True)
class RecommenderConfig:
    signals: SignalConfig = field(default_factory=SignalConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    cf: CFConfig = field(default_factory=CFConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    pools: PoolConfig = field(default_factory=PoolConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RecommenderConfig":
        """Build a config from a (possibly partial) nested dict."""
        config = cls()
        if not data:
            return config
        updates = {}
        for f in fields(cls):
            section_data = data.get(f.name)
            if not isinstance(section_data, dict):
                continue
            section = getattr(config, f.name)
            known = {sf.name for sf in fields(section)}
            updates[f.name] = replace(
                section, **{k: v for k, v in section_data.items() if k in known}
            )
        return replace(config, **updates)

    def with_overrides(self, overrides: dict[str, Any]) -> "RecommenderConfig":
        """Apply dotted overrides, e.g. {"ranking.gamma": 0.2}."""
        nested: dict[str, dict[str, Any]] = {}
        for key, value in overrides.items():
            section, _, name = key.partition(".")
            nested.setdefault(section, {})[name] = value
        merged = self.to_dict()
        for section, values in nested.items():
            if section not in merged or not isinstance(merged[section], dict):
                raise KeyError(f"Unknown config section: {section}")
            unknown = set(values) - set(merged[section])
            if unknown:
                raise KeyError(f"Unknown keys in {section}: {sorted(unknown)}")
            merged[section].update(values)
        return RecommenderConfig.from_dict(merged)


class Variant(str, Enum):
    """Ablation ladder of section 8.3."""

    M1 = "M1"  # Collaborative Filtering only
    M2 = "M2"  # + Exploration Pool
    M3 = "M3"  # + Session update (EMA state, in-session exploration refresh)
    M4 = "M4"  # + Adaptive ranking (alpha_t / beta_t with session score)

    @property
    def use_exploration(self) -> bool:
        return self != Variant.M1

    @property
    def use_session_update(self) -> bool:
        return self in (Variant.M3, Variant.M4)

    @property
    def use_adaptive_ranking(self) -> bool:
        return self == Variant.M4


DEFAULT_CONFIG = RecommenderConfig()

__all__ = [
    "SignalConfig",
    "ProfileConfig",
    "QualityConfig",
    "CFConfig",
    "SimilarityConfig",
    "PoolConfig",
    "SessionConfig",
    "RankingConfig",
    "BackgroundConfig",
    "RecommenderConfig",
    "Variant",
    "DEFAULT_CONFIG",
]
