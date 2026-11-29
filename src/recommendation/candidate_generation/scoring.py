"""Score components shared by candidate generation, session update and ranking."""

from __future__ import annotations

import numpy as np

from src.recommendation.catalog import Catalog, minmax
from src.recommendation.config import PoolConfig


def topic_scores(
    long_term: np.ndarray,
    session_state: np.ndarray | None,
    eta: float,
) -> np.ndarray:
    """TopicScore(u, g, t) = eta * P~_u(g) + (1 - eta) * S_t(g)  (section 4.7)."""
    long_term = np.asarray(long_term, dtype=np.float64)
    if session_state is None:
        session_state = np.zeros_like(long_term)
    return eta * long_term + (1.0 - eta) * np.asarray(session_state, dtype=np.float64)


def topic_relevance(movie_genres: np.ndarray, topic: np.ndarray) -> np.ndarray:
    """T(u, i, t) = (max_{g in G(i)} TopicScore(u, g, t) + 1) / 2, in [0, 1]."""
    masked = np.where(movie_genres, topic[None, :], -np.inf)
    best = masked.max(axis=1) if masked.size else np.zeros(movie_genres.shape[0])
    best = np.where(np.isfinite(best), best, 0.0)
    return np.clip((best + 1.0) / 2.0, 0.0, 1.0)


def genre_shares(genre_counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(genre_counts, dtype=np.float64)
    total = counts.sum()
    return counts / total if total > 0 else np.zeros_like(counts)


def novelty_scores(catalog: Catalog, genre_counts: np.ndarray) -> np.ndarray:
    """N(u, i) = 0.5 * genre novelty for the user + 0.5 * popularity novelty."""
    shares = genre_shares(genre_counts)
    masked = np.where(catalog.movie_genres, shares[None, :], -np.inf)
    max_share = masked.max(axis=1)
    max_share = np.where(np.isfinite(max_share), max_share, 0.0)
    genre_novelty = 1.0 - max_share
    return 0.5 * genre_novelty + 0.5 * catalog.novelty


def additive_exploration_score(
    quality: np.ndarray,
    topic: np.ndarray,
    novelty: np.ndarray,
    mask: np.ndarray,
    cfg: PoolConfig,
) -> np.ndarray:
    """Score_E(u, i) = a*Q + b*T + c*N with components min-max normalised on mask."""
    score = (
        cfg.weight_quality * minmax(quality, mask)
        + cfg.weight_topic * minmax(topic, mask)
        + cfg.weight_novelty * minmax(novelty, mask)
    )
    return np.where(mask, score, -np.inf)


def ranking_exploration_score(
    quality_norm: np.ndarray,
    novelty: np.ndarray,
    topic: np.ndarray,
) -> np.ndarray:
    """S_E(u, i, t) = Q(i) * Novelty(u, i) * TopicRelevance(u, i, t)  (section 4.8)."""
    return quality_norm * novelty * topic
