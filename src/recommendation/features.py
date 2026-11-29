"""Offline catalog features: movie quality, genre statistics and similarities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.recommendation.config import QualityConfig, SimilarityConfig


# ---------------------------------------------------------------------------
# Movie quality (section 4.5): Q(i) = v/(v+m) * R_i + m/(v+m) * C
# ---------------------------------------------------------------------------
@dataclass
class QualityStats:
    rating_count: np.ndarray
    rating_mean: np.ndarray
    quality: np.ndarray
    popularity: np.ndarray
    novelty: np.ndarray
    eligible: np.ndarray
    global_mean: float


def bayesian_average(count, mean, global_mean: float, m: float) -> np.ndarray:
    count = np.asarray(count, dtype=np.float64)
    mean = np.nan_to_num(np.asarray(mean, dtype=np.float64), nan=global_mean)
    total = count + m
    weight = np.divide(count, total, out=np.zeros_like(total), where=total > 0)  # no data -> prior C
    return weight * mean + (1.0 - weight) * global_mean


def popularity_and_novelty(count, n_users: int, max_count: float | None = None):
    """Log-normalised popularity and normalised self-information."""
    count = np.asarray(count, dtype=np.float64)
    top = max(float(max_count if max_count is not None else (count.max() if count.size else 0)), 1.0)
    popularity = np.log1p(count) / np.log1p(top)
    n_users = max(int(n_users), 1)
    self_info = -np.log2((count + 1.0) / (n_users + 1.0))
    novelty = self_info / np.log2(n_users + 1.0)
    return np.clip(popularity, 0, 1), np.clip(novelty, 0, 1)


def compute_quality(
    movie_positions: np.ndarray,
    ratings: np.ndarray,
    n_movies: int,
    n_users: int,
    cfg: QualityConfig,
    global_mean: float | None = None,
) -> QualityStats:
    count = np.bincount(movie_positions, minlength=n_movies).astype(np.int64)
    sums = np.bincount(movie_positions, weights=ratings, minlength=n_movies)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, sums / np.maximum(count, 1), np.nan)
    c = float(ratings.mean()) if global_mean is None else float(global_mean)
    quality = bayesian_average(count, mean, c, cfg.bayes_m)
    popularity, novelty = popularity_and_novelty(count, n_users)
    eligible = (count >= cfg.min_ratings_eligible) & (quality >= cfg.min_quality_eligible)
    return QualityStats(count, mean, quality, popularity, novelty, eligible, c)


# ---------------------------------------------------------------------------
# Genres: Jaccard similarity and baseline preference P_0(g)
# ---------------------------------------------------------------------------
def genre_jaccard(movie_genres: np.ndarray) -> np.ndarray:
    """Sim(g_a, g_b) = |M_a ∩ M_b| / |M_a ∪ M_b| over the movie catalog."""
    m = movie_genres.astype(np.float64)
    inter = m.T @ m
    size = np.diag(inter)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(jac, 1.0)
    return jac


def genre_statistics(
    movie_genres: np.ndarray,
    movie_positions: np.ndarray,
    ratings: np.ndarray,
    long_term_signals: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-genre movie count, rating count, mean rating and P_0(g)."""
    n_genres = movie_genres.shape[1]
    genre_of_rating = movie_genres[movie_positions].astype(np.float64)  # (n, G)
    rating_count = genre_of_rating.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_rating = np.where(rating_count > 0, (genre_of_rating.T @ ratings) / rating_count, np.nan)
        baseline = np.where(
            rating_count > 0, (genre_of_rating.T @ long_term_signals) / rating_count, 0.0
        )
    return {
        "movie_count": movie_genres.sum(axis=0).astype(np.int64),
        "rating_count": rating_count.astype(np.int64),
        "mean_rating": mean_rating,
        "baseline_preference": np.nan_to_num(baseline, nan=0.0),
        "n_genres": np.array([n_genres]),
    }


# ---------------------------------------------------------------------------
# Movie-movie similarities (Top-K per movie)
# ---------------------------------------------------------------------------
@dataclass
class SimilarityEdges:
    source: np.ndarray      # catalog positions
    target: np.ndarray      # catalog positions
    similarity: np.ndarray
    rank: np.ndarray

    def __len__(self) -> int:
        return int(self.source.size)


def _topk_rows(block: np.ndarray, row_offset: int, top_k: int):
    """Top-k positive entries per row of a similarity block."""
    sources, targets, sims, ranks = [], [], [], []
    k = min(top_k, block.shape[1] - 1) if block.shape[1] > 1 else 0
    if k <= 0:
        return sources, targets, sims, ranks
    part = np.argpartition(-block, kth=k - 1, axis=1)[:, :k]
    for r in range(block.shape[0]):
        cols = part[r]
        vals = block[r, cols]
        keep = vals > 0
        cols, vals = cols[keep], vals[keep]
        order = np.argsort(-vals, kind="stable")
        cols, vals = cols[order], vals[order]
        sources.append(np.full(cols.size, row_offset + r, dtype=np.int64))
        targets.append(cols.astype(np.int64))
        sims.append(vals.astype(np.float32))
        ranks.append(np.arange(1, cols.size + 1, dtype=np.int32))
    return sources, targets, sims, ranks


def _concat(parts) -> SimilarityEdges:
    sources, targets, sims, ranks = parts
    if not sources:
        empty = np.zeros(0, dtype=np.int64)
        return SimilarityEdges(empty, empty, np.zeros(0, np.float32), np.zeros(0, np.int32))
    return SimilarityEdges(
        np.concatenate(sources), np.concatenate(targets),
        np.concatenate(sims), np.concatenate(ranks),
    )


def item_cf_similarities(
    user_positions: np.ndarray,
    movie_positions: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_movies: int,
    cfg: SimilarityConfig,
    block_size: int = 512,
) -> SimilarityEdges:
    """Adjusted cosine (user-mean centred) with significance shrinkage."""
    user_sum = np.bincount(user_positions, weights=ratings, minlength=n_users)
    user_cnt = np.bincount(user_positions, minlength=n_users)
    user_mean = user_sum / np.maximum(user_cnt, 1)

    centred = np.zeros((n_movies, n_users), dtype=np.float32)
    centred[movie_positions, user_positions] = ratings - user_mean[user_positions]
    binary = np.zeros((n_movies, n_users), dtype=np.float32)
    binary[movie_positions, user_positions] = 1.0
    norms = np.sqrt((centred.astype(np.float64) ** 2).sum(axis=1)).astype(np.float32)

    acc = ([], [], [], [])
    for start in range(0, n_movies, block_size):
        end = min(start + block_size, n_movies)
        dots = centred[start:end] @ centred.T
        common = binary[start:end] @ binary.T
        denom = norms[start:end, None] * norms[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            sim = np.where(denom > 0, dots / denom, 0.0)
        sim *= common / np.maximum(common + cfg.shrinkage, 1e-9)
        sim[common < cfg.min_common] = 0.0
        rows = np.arange(end - start)
        sim[rows, start + rows] = 0.0
        for part, values in zip(acc, _topk_rows(sim, start, cfg.top_k)):
            part.extend(values)
    return _concat(acc)


def item_cf_dense(
    user_positions: np.ndarray,
    movie_positions: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_movies: int,
    block_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Unshrunk adjusted cosine and co-rating counts for every movie pair.

    Same quantities as ``item_cf_similarities`` before shrinkage and Top-K, kept
    dense (float32, n_movies x n_movies) so the parameter study can derive the
    edges for many (shrinkage, min_common, top_k) settings cheaply.
    """
    user_sum = np.bincount(user_positions, weights=ratings, minlength=n_users)
    user_cnt = np.bincount(user_positions, minlength=n_users)
    user_mean = user_sum / np.maximum(user_cnt, 1)
    centred = np.zeros((n_movies, n_users), dtype=np.float32)
    centred[movie_positions, user_positions] = ratings - user_mean[user_positions]
    binary = np.zeros((n_movies, n_users), dtype=np.float32)
    binary[movie_positions, user_positions] = 1.0
    norms = np.sqrt((centred.astype(np.float64) ** 2).sum(axis=1)).astype(np.float32)
    raw = np.zeros((n_movies, n_movies), dtype=np.float32)
    common = np.zeros((n_movies, n_movies), dtype=np.float32)
    for start in range(0, n_movies, block_size):
        end = min(start + block_size, n_movies)
        dots = centred[start:end] @ centred.T
        denom = norms[start:end, None] * norms[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            raw[start:end] = np.where(denom > 0, dots / denom, 0.0)
        common[start:end] = binary[start:end] @ binary.T
    return raw, common


def item_cf_edges_from_dense(
    raw: np.ndarray,
    common: np.ndarray,
    cfg: SimilarityConfig,
    block_size: int = 512,
) -> SimilarityEdges:
    """Top-K ITEM_CF edges with significance shrinkage from ``item_cf_dense`` output."""
    n = raw.shape[0]
    acc = ([], [], [], [])
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        c = common[start:end]
        sim = raw[start:end] * (c / np.maximum(c + cfg.shrinkage, 1e-9))
        sim[c < cfg.min_common] = 0.0
        rows = np.arange(end - start)
        sim[rows, start + rows] = 0.0
        for part, values in zip(acc, _topk_rows(sim, start, cfg.top_k)):
            part.extend(values)
    return _concat(acc)


def content_similarity_matrix(
    genres_a: np.ndarray,
    years_a: np.ndarray,
    genres_b: np.ndarray,
    years_b: np.ndarray,
    year_scale: float,
) -> np.ndarray:
    """Genre Jaccard x release-year proximity, shape (len(a), len(b))."""
    a = genres_a.astype(np.float32)
    b = genres_b.astype(np.float32)
    inter = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    ya = np.asarray(years_a, dtype=np.float64)[:, None]
    yb = np.asarray(years_b, dtype=np.float64)[None, :]
    gap = np.abs(ya - yb)
    year_factor = np.where(np.isnan(gap), 0.5, np.exp(-np.nan_to_num(gap) / year_scale))
    return (jac * year_factor).astype(np.float32)


def content_similarities(
    movie_genres: np.ndarray,
    release_years: np.ndarray,
    popularity: np.ndarray,
    cfg: SimilarityConfig,
    block_size: int = 512,
) -> SimilarityEdges:
    """CONTENT Top-K for every movie (fallback for movies without factors)."""
    n = movie_genres.shape[0]
    tie_break = (np.asarray(popularity, dtype=np.float32) * 1e-4)[None, :]
    acc = ([], [], [], [])
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        sim = content_similarity_matrix(
            movie_genres[start:end], release_years[start:end],
            movie_genres, release_years, cfg.content_year_scale,
        )
        sim = np.where(sim > 0, sim + tie_break, 0.0)
        rows = np.arange(end - start)
        sim[rows, start + rows] = 0.0
        for part, values in zip(acc, _topk_rows(sim, start, cfg.top_k)):
            part.extend(values)
    edges = _concat(acc)
    edges.similarity = np.minimum(edges.similarity, 1.0).astype(np.float32)
    return edges
