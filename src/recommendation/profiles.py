"""Long-term genre preference profile (section 4.3).

    P~_u(g) = N/(N+k) * P_u(g) + k/(N+k) * P_0(g)

P_u(g) is the mean long-term signal f(.) over the user's interactions with
movies of genre g, N = N_u(g) and P_0(g) the population baseline.
UNKNOWN (too little data) is deliberately different from DISINTERESTED.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.recommendation.config import ProfileConfig

UNKNOWN, DISINTERESTED, WEAK_INTEREST, INTERESTED = 0, 1, 2, 3
STATUS_NAMES = ("UNKNOWN", "DISINTERESTED", "WEAK_INTEREST", "INTERESTED")
STATUS_CODES = {name: code for code, name in enumerate(STATUS_NAMES)}


@dataclass
class GenreProfile:
    raw: np.ndarray          # P_u(g), NaN where N = 0
    smoothed: np.ndarray     # P~_u(g)
    counts: np.ndarray       # N_u(g) (real interactions, excl. pseudo counts)
    confidence: np.ndarray   # N / (N + k)
    status: np.ndarray       # status codes

    @property
    def n_genres(self) -> int:
        return int(self.smoothed.size)

    def status_names(self) -> list[str]:
        return [STATUS_NAMES[int(code)] for code in self.status]

    def mask(self, code: int) -> np.ndarray:
        return self.status == code

    @classmethod
    def empty(cls, baseline: np.ndarray) -> "GenreProfile":
        n = baseline.size
        return cls(
            raw=np.full(n, np.nan),
            smoothed=np.asarray(baseline, dtype=np.float64).copy(),
            counts=np.zeros(n, dtype=np.int64),
            confidence=np.zeros(n),
            status=np.full(n, UNKNOWN, dtype=np.int8),
        )


def smooth_and_classify(
    signal_sum: np.ndarray,
    counts: np.ndarray,
    baseline: np.ndarray,
    cfg: ProfileConfig,
    pseudo_counts: np.ndarray | None = None,
):
    """Vectorised over any leading shape (..., n_genres)."""
    signal_sum = np.asarray(signal_sum, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    eff_sum, eff_cnt = signal_sum, counts
    if pseudo_counts is not None:
        # Onboarding genres act as pseudo-observations with signal +1.
        eff_sum = signal_sum + pseudo_counts
        eff_cnt = counts + pseudo_counts
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(eff_cnt > 0, eff_sum / np.maximum(eff_cnt, 1e-12), np.nan)
    k = cfg.smoothing_k
    weight = eff_cnt / (eff_cnt + k)
    smoothed = weight * np.nan_to_num(raw, nan=0.0) + (1.0 - weight) * baseline
    status = np.full(smoothed.shape, WEAK_INTEREST, dtype=np.int8)
    status[smoothed >= cfg.interested_threshold] = INTERESTED
    status[smoothed < cfg.disinterested_threshold] = DISINTERESTED
    status[eff_cnt < cfg.min_known_interactions] = UNKNOWN
    return raw, smoothed, weight, status


def compute_profile(
    movie_genre_rows: np.ndarray,
    signals: np.ndarray,
    baseline: np.ndarray,
    cfg: ProfileConfig,
    onboarding_genres: np.ndarray | None = None,
) -> GenreProfile:
    """Profile of one user from the genre rows of the movies they interacted with.

    movie_genre_rows: bool (n_interactions, n_genres); signals: f(.) values.
    """
    n_genres = baseline.size
    if movie_genre_rows.size == 0:
        signal_sum = np.zeros(n_genres)
        counts = np.zeros(n_genres)
    else:
        rows = movie_genre_rows.astype(np.float64)
        signal_sum = rows.T @ np.asarray(signals, dtype=np.float64)
        counts = rows.sum(axis=0)
    pseudo = None
    if onboarding_genres is not None and np.any(onboarding_genres):
        pseudo = onboarding_genres.astype(np.float64) * cfg.onboarding_pseudo_count
    raw, smoothed, weight, status = smooth_and_classify(signal_sum, counts, baseline, cfg, pseudo)
    return GenreProfile(raw, smoothed, counts.astype(np.int64), weight, status)


def compute_profiles_bulk(
    user_positions: np.ndarray,
    movie_positions: np.ndarray,
    signals: np.ndarray,
    movie_genres: np.ndarray,
    n_users: int,
    baseline: np.ndarray,
    cfg: ProfileConfig,
    onboarding: np.ndarray | None = None,
):
    """Profiles of all users at once; returns arrays of shape (n_users, n_genres)."""
    n_genres = movie_genres.shape[1]
    signal_sum = np.zeros((n_users, n_genres))
    counts = np.zeros((n_users, n_genres))
    genre_rows = movie_genres[movie_positions]
    for g in range(n_genres):
        hit = genre_rows[:, g]
        signal_sum[:, g] = np.bincount(user_positions[hit], weights=signals[hit], minlength=n_users)
        counts[:, g] = np.bincount(user_positions[hit], minlength=n_users)
    pseudo = None
    if onboarding is not None:
        pseudo = onboarding.astype(np.float64) * cfg.onboarding_pseudo_count
    raw, smoothed, weight, status = smooth_and_classify(signal_sum, counts, baseline, cfg, pseudo)
    return raw, smoothed, counts.astype(np.int64), weight, status


def profile_from_rows(raw, smoothed, counts, confidence, status) -> GenreProfile:
    return GenreProfile(
        np.asarray(raw, dtype=np.float64),
        np.asarray(smoothed, dtype=np.float64),
        np.asarray(counts, dtype=np.int64),
        np.asarray(confidence, dtype=np.float64),
        np.asarray(status, dtype=np.int8),
    )
