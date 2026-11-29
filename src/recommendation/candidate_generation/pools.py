"""Preference Pool, Exploration Pool and cold-start pool (sections 4.4, 4.5, 6.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.recommendation.candidate_generation.scoring import (
    additive_exploration_score,
    novelty_scores,
    topic_relevance,
    topic_scores,
)
from src.recommendation.catalog import Catalog
from src.recommendation.config import RecommenderConfig
from src.recommendation.profiles import DISINTERESTED, INTERESTED, UNKNOWN, GenreProfile

UNEXPLORED, ADJACENT, DISTANT, SESSION = "UNEXPLORED", "ADJACENT", "DISTANT", "SESSION"


@dataclass
class Pool:
    positions: np.ndarray                     # catalog positions, best first
    base_scores: np.ndarray
    groups: list[str | None] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.positions.size)

    @classmethod
    def empty(cls) -> "Pool":
        return cls(np.zeros(0, dtype=np.int64), np.zeros(0), [])


def top_n(scores: np.ndarray, allowed: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n highest scores among allowed entries, best first."""
    candidates = np.flatnonzero(allowed & np.isfinite(scores))
    if candidates.size == 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    if candidates.size > n:
        part = np.argpartition(-scores[candidates], n - 1)[:n]
        candidates = candidates[part]
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order]


# ---------------------------------------------------------------------------
# Preference Pool (Collaborative Filtering)
# ---------------------------------------------------------------------------
def preference_pool(
    predicted: np.ndarray,
    excluded: np.ndarray,
    catalog: Catalog,
    cfg: RecommenderConfig,
) -> Pool:
    """Top-N by predicted rating; predicted is aligned with catalog (NaN = no factors)."""
    allowed = (
        ~excluded
        & catalog.has_cf
        & (catalog.rating_count >= cfg.cf.min_item_ratings)
        & np.isfinite(predicted)
    )
    positions = top_n(predicted, allowed, cfg.pools.preference_size)
    return Pool(positions, predicted[positions], [None] * positions.size)


# ---------------------------------------------------------------------------
# Exploration Pool
# ---------------------------------------------------------------------------
@dataclass
class GenreGroups:
    unexplored: np.ndarray   # genre indices in priority order
    adjacent: np.ndarray
    distant: np.ndarray
    interested: np.ndarray
    disinterested: np.ndarray
    adjacency: np.ndarray    # max Jaccard to an interested genre


def exploration_genre_groups(profile: GenreProfile, catalog: Catalog, cfg: RecommenderConfig) -> GenreGroups:
    pools = cfg.pools
    status = profile.status
    interested = np.flatnonzero(status == INTERESTED)
    disinterested_mask = status == DISINTERESTED
    open_mask = (status != INTERESTED) & ~disinterested_mask

    if interested.size:
        jac = catalog.genre_jaccard[:, interested].copy()
        jac[interested, np.arange(interested.size)] = 0.0
        adjacency = jac.max(axis=1)
    else:
        adjacency = np.zeros(catalog.n_genres)

    popularity_order = np.argsort(-catalog.genre_rating_count, kind="stable")

    unexplored_mask = (status == UNKNOWN) & ~disinterested_mask
    if not unexplored_mask.any():
        # Everything is known: use the least explored genres instead.
        pool = np.flatnonzero(open_mask) if open_mask.any() else np.flatnonzero(~disinterested_mask)
        least = pool[np.argsort(profile.counts[pool], kind="stable")][: pools.fallback_unexplored_genres]
        unexplored_mask = np.zeros(catalog.n_genres, dtype=bool)
        unexplored_mask[least] = True
    unexplored = [g for g in popularity_order if unexplored_mask[g]]

    if interested.size:
        adjacent_mask = open_mask & (adjacency >= pools.adjacent_threshold)
        distant_mask = open_mask & (adjacency < pools.distant_threshold)
    else:
        adjacent_mask = np.zeros(catalog.n_genres, dtype=bool)
        distant_mask = np.zeros(catalog.n_genres, dtype=bool)
    adjacent = sorted(np.flatnonzero(adjacent_mask), key=lambda g: -adjacency[g])
    distant = [g for g in popularity_order if distant_mask[g]]

    return GenreGroups(
        np.asarray(unexplored, dtype=np.int64),
        np.asarray(adjacent, dtype=np.int64),
        np.asarray(distant, dtype=np.int64),
        interested,
        np.flatnonzero(disinterested_mask),
        adjacency,
    )


def round_robin(
    candidates: np.ndarray,
    genres: np.ndarray,
    scores: np.ndarray,
    movie_genres: np.ndarray,
    quota: int,
    taken: np.ndarray,
) -> list[int]:
    """Pick up to quota movies, cycling over genres (best-scored first)."""
    if quota <= 0 or genres.size == 0:
        return []
    lists = []
    for g in genres:
        members = np.flatnonzero(candidates & movie_genres[:, g])
        if members.size:
            members = members[np.lexsort((members, -scores[members]))]
            lists.append(members)
    pointers = [0] * len(lists)
    picked: list[int] = []
    while len(picked) < quota and lists:
        progressed = False
        for li, members in enumerate(lists):
            while pointers[li] < members.size and taken[members[pointers[li]]]:
                pointers[li] += 1
            if pointers[li] < members.size:
                pos = int(members[pointers[li]])
                taken[pos] = True
                picked.append(pos)
                pointers[li] += 1
                progressed = True
                if len(picked) >= quota:
                    break
        if not progressed:
            break
    return picked


def exploration_pool(
    profile: GenreProfile,
    catalog: Catalog,
    excluded: np.ndarray,
    cfg: RecommenderConfig,
    session_state: np.ndarray | None = None,
) -> Pool:
    """Unexplored / Adjacent / Distant groups (40% / 40% / 20% of 200)."""
    pools = cfg.pools
    groups = exploration_genre_groups(profile, catalog, cfg)
    movie_genres = catalog.movie_genres

    has_genre = movie_genres.any(axis=1)
    disliked = np.zeros(catalog.n_genres, dtype=bool)
    disliked[groups.disinterested] = True
    only_disliked = has_genre & ~(movie_genres & ~disliked[None, :]).any(axis=1)
    base = catalog.eligible & ~excluded & has_genre & ~only_disliked

    topic = topic_relevance(movie_genres, topic_scores(profile.smoothed, session_state, cfg.session.eta_long_term))
    novelty = novelty_scores(catalog, profile.counts)
    scores = additive_exploration_score(catalog.quality, topic, novelty, base, pools)

    def touches(genres: np.ndarray) -> np.ndarray:
        if genres.size == 0:
            return np.zeros(catalog.n_movies, dtype=bool)
        return movie_genres[:, genres].any(axis=1)

    interested_any = touches(groups.interested)
    candidates = {
        UNEXPLORED: base & touches(groups.unexplored),
        ADJACENT: base & touches(groups.adjacent),
        DISTANT: base & touches(groups.distant) & ~interested_any,
    }
    genre_lists = {UNEXPLORED: groups.unexplored, ADJACENT: groups.adjacent, DISTANT: groups.distant}

    total = pools.exploration_size
    quotas = {
        UNEXPLORED: int(round(total * pools.unexplored_ratio)),
        ADJACENT: int(round(total * pools.adjacent_ratio)),
    }
    quotas[DISTANT] = max(total - quotas[UNEXPLORED] - quotas[ADJACENT], 0)

    taken = np.zeros(catalog.n_movies, dtype=bool)
    selected: dict[str, list[int]] = {name: [] for name in quotas}
    for name in (UNEXPLORED, ADJACENT, DISTANT):
        selected[name] = round_robin(
            candidates[name], genre_lists[name], scores, movie_genres, quotas[name], taken
        )
    # Unfilled quota is offered to the other groups (in order); the pool may
    # still end up smaller than 200 when not enough movies pass the filters.
    missing = total - sum(len(v) for v in selected.values())
    for name in (UNEXPLORED, ADJACENT, DISTANT):
        if missing <= 0:
            break
        extra = round_robin(candidates[name], genre_lists[name], scores, movie_genres, missing, taken)
        selected[name].extend(extra)
        missing -= len(extra)

    positions, group_names = [], []
    for name in (UNEXPLORED, ADJACENT, DISTANT):
        positions.extend(selected[name])
        group_names.extend([name] * len(selected[name]))
    positions_arr = np.asarray(positions, dtype=np.int64)
    base_scores = scores[positions_arr] if positions_arr.size else np.zeros(0)
    order = np.argsort(-base_scores, kind="stable")
    return Pool(positions_arr[order], base_scores[order], [group_names[i] for i in order])


# ---------------------------------------------------------------------------
# Cold start (section 6.1)
# ---------------------------------------------------------------------------
def cold_start_scores(catalog: Catalog, cfg: RecommenderConfig, onboarding: np.ndarray | None) -> np.ndarray:
    w = cfg.pools.cold_start_quality_weight
    score = w * catalog.quality_norm + (1.0 - w) * catalog.popularity
    if onboarding is not None and onboarding.any():
        score = score + cfg.pools.onboarding_boost * catalog.movie_genres[:, onboarding].any(axis=1)
    return score


def cold_start_pool(
    catalog: Catalog,
    excluded: np.ndarray,
    cfg: RecommenderConfig,
    onboarding: np.ndarray | None = None,
) -> Pool:
    """Good and popular movies spread over many genres (onboarding genres first)."""
    scores = cold_start_scores(catalog, cfg, onboarding)
    allowed = ~excluded & (catalog.rating_count >= cfg.quality.min_ratings_eligible)
    order = list(np.argsort(-catalog.genre_rating_count, kind="stable"))
    if onboarding is not None and onboarding.any():
        chosen = [g for g in order if onboarding[g]]
        order = chosen + [g for g in order if not onboarding[g]]
    taken = np.zeros(catalog.n_movies, dtype=bool)
    picked = round_robin(
        allowed, np.asarray(order, dtype=np.int64), scores,
        catalog.movie_genres, cfg.pools.preference_size, taken,
    )
    positions = np.asarray(picked, dtype=np.int64)
    if positions.size:
        positions = positions[np.argsort(-scores[positions], kind="stable")]
    return Pool(positions, scores[positions] if positions.size else np.zeros(0), [None] * positions.size)
