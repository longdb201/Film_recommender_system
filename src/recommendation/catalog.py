"""In-memory view of the movie catalog used by every algorithm.

All per-movie arrays are aligned with ``movie_ids`` (catalog position = index).
The same structure is built by the offline pipeline (from raw data) and by the
online services (from the precomputed tables of the active pipeline run).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def minmax(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Min-max normalise to [0, 1]; constant input maps to 0.5."""
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    if values.size == 0:
        return out
    selected = values if mask is None else values[mask]
    finite = selected[np.isfinite(selected)]
    if finite.size == 0:
        return out
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-12:
        out[:] = 0.5
    else:
        out = (values - lo) / (hi - lo)
    out = np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)
    return out


@dataclass
class Catalog:
    movie_ids: np.ndarray            # int64 (n_movies,)
    titles: list[str]
    release_years: np.ndarray        # float64, NaN when unknown
    genre_ids: np.ndarray            # int64 (n_genres,)
    genre_names: list[str]
    movie_genres: np.ndarray         # bool (n_movies, n_genres)
    rating_count: np.ndarray         # int64
    rating_mean: np.ndarray          # float64, NaN when no rating
    quality: np.ndarray              # Bayesian average Q(i)
    popularity: np.ndarray           # [0, 1] log-normalised popularity
    novelty: np.ndarray              # [0, 1] normalised self-information
    cf_baseline: np.ndarray          # mu + b_i, NaN when the movie has no factors
    has_cf: np.ndarray               # bool: movie has latent factors
    eligible: np.ndarray             # bool: passes the exploration quality gate
    global_mean: float
    genre_jaccard: np.ndarray        # (n_genres, n_genres), diagonal = 1
    genre_baseline: np.ndarray       # P_0(g)
    genre_rating_count: np.ndarray   # ratings per genre (used for priorities)
    pipeline_run_id: int | None = None
    version: str = ""
    is_new: np.ndarray | None = None  # bool: added after the pipeline snapshot
    movie_index: dict[int, int] = field(default_factory=dict)
    genre_index: dict[int, int] = field(default_factory=dict)
    quality_norm: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        self.movie_ids = np.asarray(self.movie_ids, dtype=np.int64)
        self.genre_ids = np.asarray(self.genre_ids, dtype=np.int64)
        self.movie_index = {int(m): i for i, m in enumerate(self.movie_ids)}
        self.genre_index = {int(g): i for i, g in enumerate(self.genre_ids)}
        self.quality_norm = minmax(self.quality)
        if self.is_new is None:
            self.is_new = np.zeros(self.movie_ids.size, dtype=bool)
        # Dense id -> position table (movie ids are compact integers), -1 = unknown.
        size = int(self.movie_ids.max()) + 1 if self.movie_ids.size and self.movie_ids.min() >= 0 else 0
        self._lookup = np.full(size, -1, dtype=np.int64)
        if size:
            self._lookup[self.movie_ids] = np.arange(self.movie_ids.size, dtype=np.int64)

    @property
    def n_movies(self) -> int:
        return int(self.movie_ids.size)

    @property
    def n_genres(self) -> int:
        return int(self.genre_ids.size)

    def positions(self, movie_ids) -> np.ndarray:
        """Catalog positions for movie IDs (-1 for unknown IDs)."""
        if isinstance(movie_ids, np.ndarray):
            ids = movie_ids.astype(np.int64, copy=False).ravel()
        else:
            ids = np.fromiter((int(m) for m in movie_ids), dtype=np.int64)
        out = np.full(ids.size, -1, dtype=np.int64)
        valid = (ids >= 0) & (ids < self._lookup.size)
        out[valid] = self._lookup[ids[valid]]
        return out

    def mask_of(self, movie_ids) -> np.ndarray:
        mask = np.zeros(self.n_movies, dtype=bool)
        pos = self.positions(movie_ids)
        mask[pos[pos >= 0]] = True
        return mask

    def genre_names_of(self, position: int) -> list[str]:
        return [self.genre_names[g] for g in np.flatnonzero(self.movie_genres[position])]

    def genre_mask_of(self, movie_id: int) -> np.ndarray:
        pos = self.movie_index.get(int(movie_id))
        if pos is None:
            return np.zeros(self.n_genres, dtype=bool)
        return self.movie_genres[pos]


def genre_matrix(
    movie_ids: np.ndarray,
    genre_ids: np.ndarray,
    links: list[tuple[int, int]],
) -> np.ndarray:
    """Multi-hot (n_movies, n_genres) matrix from (movie_id, genre_id) pairs."""
    movie_pos = {int(m): i for i, m in enumerate(movie_ids)}
    genre_pos = {int(g): i for i, g in enumerate(genre_ids)}
    matrix = np.zeros((len(movie_ids), len(genre_ids)), dtype=bool)
    for movie_id, genre_id in links:
        mi = movie_pos.get(int(movie_id))
        gi = genre_pos.get(int(genre_id))
        if mi is not None and gi is not None:
            matrix[mi, gi] = True
    return matrix
