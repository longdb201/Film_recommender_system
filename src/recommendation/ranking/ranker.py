"""Final ranking (section 4.8).

    Score(u,i,t) = alpha_t * S_P(u,i) + beta_t * S_S(u,i,t) + gamma * S_E(u,i,t)
    alpha_t = max(1 / (1 + rho * n_t), alpha_floor),  beta_t = 1 - alpha_t

All components are normalised to [0, 1] by min-max over the request's
candidate set before being combined (a constant component maps to 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from src.recommendation.candidate_generation.scoring import (
    novelty_scores,
    ranking_exploration_score,
    topic_relevance,
    topic_scores,
)
from src.recommendation.catalog import Catalog, minmax
from src.recommendation.config import RecommenderConfig, Variant
from src.recommendation.profiles import GenreProfile
from src.recommendation.session.state import Neighbours, SessionState, adaptive_weights, session_scores

PREFERENCE, EXPLORATION, NEW = "PREFERENCE", "EXPLORATION", "NEW"
_POOL_PRIORITY = {PREFERENCE: 0, EXPLORATION: 1, NEW: 2}


@dataclass
class RankCandidate:
    movie_id: int
    pool_type: str
    group: str | None
    cf_score: float
    base_score: float = 0.0


@dataclass
class RankedItem:
    movie_id: int
    rank: int
    score: float
    pool_type: str
    group: str | None
    components: dict[str, float]
    reason: dict = field(default_factory=dict)


@dataclass
class RankingResult:
    items: list[RankedItem]
    alpha: float
    beta: float
    gamma: float
    candidate_count: int


def new_movie_candidates(
    catalog: Catalog,
    excluded: np.ndarray,
    topic: np.ndarray,
    limit: int,
) -> np.ndarray:
    """Movies without latent factors (added after training), most relevant first."""
    if limit <= 0:
        return np.zeros(0, dtype=np.int64)
    allowed = catalog.is_new & ~catalog.has_cf & ~excluded & catalog.movie_genres.any(axis=1)
    positions = np.flatnonzero(allowed)
    if positions.size == 0:
        return positions
    relevance = topic_relevance(catalog.movie_genres[positions], topic)
    order = np.lexsort((-catalog.quality[positions], -relevance))
    return positions[order][:limit]


def _dedupe(candidates: list[RankCandidate]) -> list[RankCandidate]:
    best: dict[int, RankCandidate] = {}
    for cand in candidates:
        current = best.get(cand.movie_id)
        if current is None or _POOL_PRIORITY[cand.pool_type] < _POOL_PRIORITY[current.pool_type]:
            best[cand.movie_id] = cand
    return list(best.values())


def rank(
    candidates: list[RankCandidate],
    *,
    catalog: Catalog,
    profile: GenreProfile,
    session: SessionState | None,
    neighbours: Neighbours,
    excluded_ids: set[int],
    as_of: datetime,
    variant: Variant,
    cfg: RecommenderConfig,
    cold_start: bool = False,
) -> RankingResult:
    rc = cfg.ranking
    pool = [
        c for c in _dedupe(candidates)
        if c.movie_id not in excluded_ids
        and (variant.use_exploration or c.pool_type == PREFERENCE)
    ]
    n = len(pool)
    if n == 0:
        return RankingResult([], 1.0, 0.0, rc.gamma if variant.use_exploration else 0.0, 0)

    ids = np.array([c.movie_id for c in pool], dtype=np.int64)
    pos = catalog.positions(ids)
    known = pos >= 0
    safe_pos = np.where(known, pos, 0)

    # S_P: CF predicted rating, normalised over the candidate set.
    s_p = minmax(np.array([c.cf_score for c in pool], dtype=np.float64))

    # S_E: quality x novelty x topic relevance (session-aware from M3 on).
    use_session = variant.use_session_update and session is not None
    state_vec = session.genre_scores if use_session else None
    topic = topic_scores(profile.smoothed, state_vec, cfg.session.eta_long_term)
    genre_rows = np.where(known[:, None], catalog.movie_genres[safe_pos], False)
    relevance = topic_relevance(genre_rows, topic)
    genre_counts = profile.counts + (session.genre_counts if use_session else 0)
    novelty = novelty_scores(catalog, genre_counts)[safe_pos]
    quality = np.where(known, catalog.quality_norm[safe_pos], 0.5)
    novelty = np.where(known, novelty, 1.0)
    s_e = minmax(ranking_exploration_score(quality, novelty, relevance))

    # S_S: similarity to the movies of the current session (M4).
    alpha, beta = 1.0, 0.0
    s_s = np.zeros(n)
    best_event = np.full(n, -1)
    best_sim = np.zeros(n)
    events = session.events if session is not None else []
    if variant.use_adaptive_ranking and events:
        alpha, beta = adaptive_weights(len(events), rc.rho, rc.alpha_floor)
        s_s, best_event, best_sim = session_scores(
            ids, events, neighbours, as_of, cfg.session, cfg.similarity, rc.epsilon
        )
    s_s_norm = minmax(s_s)
    gamma = rc.gamma if variant.use_exploration else 0.0

    final = alpha * s_p + beta * s_s_norm + gamma * s_e
    order = list(np.lexsort((ids, -final)))
    top = _reserve_slots(order, pool, final, ids, rc, variant.use_exploration)

    items: list[RankedItem] = []
    for rank_no, i in enumerate(top, start=1):
        cand = pool[i]
        components = {
            "preference": round(float(s_p[i]), 4),
            "session": round(float(s_s_norm[i]), 4),
            "exploration": round(float(s_e[i]), 4),
            "cf_score": round(float(cand.cf_score), 4),
            "topic_relevance": round(float(relevance[i]), 4),
        }
        reason = _reason(cand, int(best_event[i]), events, float(best_sim[i]), beta, catalog, pos[i], topic,
                         cold_start)
        items.append(RankedItem(cand.movie_id, rank_no, float(final[i]), cand.pool_type, cand.group, components, reason))
    return RankingResult(items, alpha, beta, gamma, n)


def _reserve_slots(order, pool, final, ids, rc, use_exploration: bool) -> list[int]:
    """Top-N by final score with minimum slots for new movies and the Exploration Pool.

    ``exploration_slots`` counts the reserved new-movie slots; the remaining
    reserved slots go to Exploration Pool movies (new movies, having maximal
    novelty, would otherwise crowd them out).
    """
    chosen: list[int] = []
    if use_exploration:
        chosen += [i for i in order if pool[i].pool_type == NEW][: rc.new_movie_slots]
        missing = max(rc.exploration_slots - len(chosen), 0)
        chosen += [i for i in order if pool[i].pool_type == EXPLORATION][:missing]
    chosen = chosen[: rc.top_n]
    taken = set(chosen)
    rest = [i for i in order if i not in taken][: max(rc.top_n - len(chosen), 0)]
    return sorted(chosen + rest, key=lambda i: (-final[i], ids[i]))


STRONG_SIMILARITY = 0.15


def _reason(cand, event_index, events, similarity, beta, catalog, position, topic, cold_start) -> dict:
    if beta > 0 and event_index >= 0 and similarity >= STRONG_SIMILARITY:
        return {"type": "SIMILAR_TO_SESSION", "movie_id": int(events[event_index].movie_id)}
    genres = []
    if position >= 0:
        idx = np.flatnonzero(catalog.movie_genres[position])
        idx = idx[np.argsort(-topic[idx], kind="stable")] if idx.size else idx
        genres = [catalog.genre_names[g] for g in idx[:2]]
    if cand.pool_type == NEW:
        return {"type": "NEW_MOVIE", "genres": genres}
    if cand.pool_type == EXPLORATION:
        kind = {"SESSION": "SESSION_TREND"}.get(cand.group or "", f"EXPLORE_{cand.group}")
        return {"type": kind, "genres": genres}
    return {"type": "POPULAR_QUALITY" if cold_start else "LONG_TERM_PREFERENCE", "genres": genres}
