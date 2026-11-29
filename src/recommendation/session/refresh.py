"""Incremental Exploration Pool update inside a session (section 4.7).

No SVD retraining, no Preference Pool regeneration and no long-term profile
recomputation happen here: only the session copy of the Exploration Pool is
rescored and at most ``max_replacements`` movies are swapped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src.recommendation.candidate_generation.pools import DISTANT, SESSION, UNEXPLORED
from src.recommendation.candidate_generation.scoring import (
    additive_exploration_score,
    novelty_scores,
    topic_relevance,
    topic_scores,
)
from src.recommendation.catalog import Catalog
from src.recommendation.config import RecommenderConfig
from src.recommendation.profiles import GenreProfile
from src.recommendation.session.state import SessionCandidateRow, SessionState, max_state_change


@dataclass
class RefreshDecision:
    triggered: bool
    reason: str
    max_change: float
    positives: int


@dataclass
class RefreshResult:
    replaced: int = 0
    removed: list[int] = field(default_factory=list)
    added: list[int] = field(default_factory=list)
    hot_genres: list[int] = field(default_factory=list)


def should_refresh(state: SessionState, cfg: RecommenderConfig) -> RefreshDecision:
    s = cfg.session
    change = max_state_change(state)
    if state.positives_since_refresh < s.refresh_min_positive:
        return RefreshDecision(False, "NOT_ENOUGH_POSITIVE_SIGNALS", change, state.positives_since_refresh)
    if change < s.refresh_min_change:
        return RefreshDecision(False, "STATE_CHANGE_TOO_SMALL", change, state.positives_since_refresh)
    return RefreshDecision(True, "TRIGGERED", change, state.positives_since_refresh)


def refresh_exploration(
    state: SessionState,
    profile: GenreProfile,
    catalog: Catalog,
    excluded: np.ndarray,
    cf_score_of,
    cfg: RecommenderConfig,
) -> RefreshResult:
    """Rescore the session pool and replace its weakest movies.

    excluded: catalog mask of Preference Pool + interacted movies.
    cf_score_of: callable(positions) -> predicted ratings for new candidates.
    """
    s = cfg.session
    topic = topic_scores(profile.smoothed, state.genre_scores, s.eta_long_term)
    relevance = topic_relevance(catalog.movie_genres, topic)
    novelty = novelty_scores(catalog, profile.counts + state.genre_counts)

    # 1. Genres currently drawing interest (TopicScore top-k with S_t > 0).
    hot = [int(g) for g in np.argsort(-topic, kind="stable") if state.genre_scores[g] > 0][: s.hot_genres]

    current_ids = state.candidate_ids()
    current_mask = catalog.mask_of(current_ids)
    new_pool = (
        catalog.eligible & ~excluded & ~current_mask
        & (catalog.movie_genres[:, hot].any(axis=1) if hot else np.zeros(catalog.n_movies, bool))
    )
    scoring_mask = new_pool | current_mask
    scores = additive_exploration_score(catalog.quality, relevance, novelty, scoring_mask, cfg.pools)

    # 2. Rescore current candidates.
    for row in state.candidates:
        pos = catalog.movie_index.get(row.movie_id)
        row.current_score = float(scores[pos]) if pos is not None and np.isfinite(scores[pos]) else 0.0

    result = RefreshResult(hot_genres=hot)
    if not hot or not new_pool.any():
        _rerank(state)
        return result

    # 3. Removable rows: lowest current_score, protecting a floor of UNEXPLORED/DISTANT.
    floors = {
        group: int(math.ceil(state.initial_group_counts.get(group, 0) * s.protected_group_floor))
        for group in (UNEXPLORED, DISTANT)
    }
    group_counts: dict[str, int] = {}
    for row in state.candidates:
        group_counts[row.group] = group_counts.get(row.group, 0) + 1
    removable = sorted(state.candidates, key=lambda r: r.current_score)

    # 4. Best new candidates from the hot genres.
    new_positions = np.flatnonzero(new_pool)
    new_positions = new_positions[np.argsort(-scores[new_positions], kind="stable")][: s.max_replacements]
    new_cf = cf_score_of(new_positions) if new_positions.size else np.zeros(0)

    # 5. Pairwise swap while the newcomer beats the weakest current movie.
    removed_ids: set[int] = set()
    additions: list[SessionCandidateRow] = []
    r_idx = 0
    for k, pos in enumerate(new_positions):
        if len(additions) >= s.max_replacements:
            break
        while r_idx < len(removable):
            candidate = removable[r_idx]
            floor = floors.get(candidate.group)
            if floor is not None and group_counts.get(candidate.group, 0) - 1 < floor:
                r_idx += 1
                continue
            break
        if r_idx >= len(removable):
            break
        weakest = removable[r_idx]
        if scores[pos] <= weakest.current_score:
            break
        removed_ids.add(weakest.movie_id)
        group_counts[weakest.group] = group_counts.get(weakest.group, 0) - 1
        r_idx += 1
        additions.append(SessionCandidateRow(
            movie_id=int(catalog.movie_ids[pos]),
            group=SESSION,
            origin="REFRESH",
            base_score=float(scores[pos]),
            cf_score=float(new_cf[k]),
            current_score=float(scores[pos]),
        ))

    if additions:
        state.candidates = [r for r in state.candidates if r.movie_id not in removed_ids] + additions
        result.replaced = len(additions)
        result.removed = sorted(removed_ids)
        result.added = [row.movie_id for row in additions]
    _rerank(state)
    return result


def mark_refreshed(state: SessionState) -> None:
    state.genre_baseline = state.genre_scores.copy()
    state.positives_since_refresh = 0
    state.refresh_count += 1


def _rerank(state: SessionState) -> None:
    state.candidates.sort(key=lambda r: -r.current_score)
