"""Small synthetic catalogs for unit tests (no database)."""

import numpy as np

from src.recommendation.catalog import Catalog
from src.recommendation.features import genre_jaccard

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi"]


def make_catalog(n_per_genre: int = 30, seed: int = 0, extra_new: int = 0) -> Catalog:
    """Each movie has a primary genre and sometimes a secondary one."""
    rng = np.random.default_rng(seed)
    n_genres = len(GENRES)
    n = n_per_genre * n_genres + extra_new
    movie_genres = np.zeros((n, n_genres), dtype=bool)
    for i in range(n):
        g = i % n_genres
        movie_genres[i, g] = True
        if i % 4 == 0:
            movie_genres[i, (g + 1) % n_genres] = True
    rating_count = rng.integers(25, 500, n)
    quality = rng.uniform(3.0, 4.6, n)
    is_new = np.zeros(n, dtype=bool)
    has_cf = np.ones(n, dtype=bool)
    if extra_new:
        is_new[-extra_new:] = True
        has_cf[-extra_new:] = False
        rating_count[-extra_new:] = 0
        quality[-extra_new:] = 3.6
    return Catalog(
        movie_ids=np.arange(1, n + 1),
        titles=[f"Movie {i}" for i in range(1, n + 1)],
        release_years=rng.integers(1960, 2000, n).astype(float),
        genre_ids=np.arange(1, n_genres + 1),
        genre_names=list(GENRES),
        movie_genres=movie_genres,
        rating_count=rating_count,
        rating_mean=quality,
        quality=quality,
        popularity=np.log1p(rating_count) / np.log1p(rating_count.max()),
        novelty=rng.uniform(0.2, 0.9, n),
        cf_baseline=np.where(has_cf, quality, np.nan),
        has_cf=has_cf,
        eligible=(rating_count >= 20) & (quality >= 3.5),
        global_mean=3.6,
        genre_jaccard=genre_jaccard(movie_genres),
        genre_baseline=np.full(n_genres, 0.3),
        genre_rating_count=np.arange(n_genres, 0, -1).astype(float) * 100,
        is_new=is_new,
    )
