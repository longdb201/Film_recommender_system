"""Session state (section 4.6) and session score S_S (section 4.8)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from src.recommendation.config import SessionConfig, SimilarityConfig
from src.recommendation.signals import is_positive


@dataclass
class SessionEvent:
    movie_id: int
    signal: float            # E(r)
    occurred_at: datetime


@dataclass
class SessionCandidateRow:
    movie_id: int
    group: str               # UNEXPLORED / ADJACENT / DISTANT / SESSION
    origin: str              # INITIAL / REFRESH
    base_score: float
    cf_score: float
    current_score: float


@dataclass
class SessionState:
    """In-memory working copy of a session; persisted by the session service."""

    genre_scores: np.ndarray                 # S_t(g)
    genre_baseline: np.ndarray               # S_ref(g): snapshot at the last refresh
    genre_counts: np.ndarray
    genre_last_at: list[datetime | None]
    interaction_count: int = 0
    positive_count: int = 0
    positives_since_refresh: int = 0
    refresh_count: int = 0
    events: list[SessionEvent] = field(default_factory=list)
    candidates: list[SessionCandidateRow] = field(default_factory=list)
    initial_group_counts: dict[str, int] = field(default_factory=dict)
    last_interaction_at: datetime | None = None

    @classmethod
    def new(cls, n_genres: int) -> "SessionState":
        return cls(
            genre_scores=np.zeros(n_genres),
            genre_baseline=np.zeros(n_genres),
            genre_counts=np.zeros(n_genres, dtype=np.int64),
            genre_last_at=[None] * n_genres,
        )

    def seed_candidates(self, rows: list[SessionCandidateRow]) -> None:
        self.candidates = list(rows)
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.group] = counts.get(row.group, 0) + 1
        self.initial_group_counts = counts

    def candidate_ids(self) -> set[int]:
        return {row.movie_id for row in self.candidates}


def apply_event(
    state: SessionState,
    genre_mask: np.ndarray,
    event: SessionEvent,
    cfg: SessionConfig,
) -> None:
    """EMA update S_t(g) = beta*S_{t-1}(g) + (1-beta)*E(r) for the movie's genres only."""
    beta = cfg.ema_beta
    idx = np.flatnonzero(genre_mask)
    state.genre_scores[idx] = beta * state.genre_scores[idx] + (1.0 - beta) * event.signal
    state.genre_counts[idx] += 1
    for g in idx:
        state.genre_last_at[g] = event.occurred_at
    state.interaction_count += 1
    if is_positive(event.signal):
        state.positive_count += 1
        state.positives_since_refresh += 1
    state.events.append(event)
    state.last_interaction_at = event.occurred_at


def max_state_change(state: SessionState) -> float:
    if state.genre_scores.size == 0:
        return 0.0
    return float(np.max(np.abs(state.genre_scores - state.genre_baseline)))


def adaptive_weights(n_interactions: int, rho: float, alpha_floor: float) -> tuple[float, float]:
    """alpha_t = 1 / (1 + rho * n_t) (floored), beta_t = 1 - alpha_t."""
    alpha = 1.0 / (1.0 + rho * max(n_interactions, 0))
    alpha = max(alpha, alpha_floor)
    return alpha, 1.0 - alpha


Neighbours = dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
"""movie_id -> (neighbour_ids, similarities, is_content flags)."""


def session_scores(
    candidate_ids: np.ndarray,
    events: list[SessionEvent],
    neighbours: Neighbours,
    as_of: datetime,
    session_cfg: SessionConfig,
    similarity_cfg: SimilarityConfig,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """S_S(u,i,t) = sum_j w_j Sim(i,j) / (sum_j |w_j| + eps), w_j = E(r_uj) e^{-lambda dt_j}.

    Returns (scores in [-1, 1], index of the strongest positive contributing
    event or -1, raw similarity to that event).
    """
    n = candidate_ids.size
    if n == 0 or not events:
        return np.zeros(n), np.full(n, -1), np.zeros(n)
    position = {int(m): i for i, m in enumerate(candidate_ids)}
    lam = session_cfg.decay_lambda_per_minute
    numerator = np.zeros(n)
    best_contrib = np.zeros(n)
    best_event = np.full(n, -1)
    best_sim = np.zeros(n)
    total_weight = 0.0
    for event_index, event in enumerate(events):
        dt_minutes = max((as_of - event.occurred_at).total_seconds() / 60.0, 0.0)
        weight = event.signal * math.exp(-lam * dt_minutes)
        total_weight += abs(weight)
        if weight == 0.0:
            continue
        entry = neighbours.get(int(event.movie_id))
        if entry is None:
            continue
        ids, sims, is_content = entry
        sims = np.where(is_content, sims * similarity_cfg.content_weight, sims)
        sim_vec = np.zeros(n)
        for neighbour, sim in zip(ids, sims):
            i = position.get(int(neighbour))
            if i is not None and sim > sim_vec[i]:
                sim_vec[i] = sim
        contribution = weight * sim_vec
        numerator += contribution
        better = contribution > best_contrib
        best_contrib[better] = contribution[better]
        best_event[better] = event_index
        best_sim[better] = sim_vec[better]
    scores = numerator / (total_weight + epsilon)
    return np.clip(scores, -1.0, 1.0), best_event, best_sim
