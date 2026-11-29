"""Load data from PostgreSQL into numpy structures.

Visibility rule (used everywhere data reaches the recommender): an interaction
is *visible* when it is an online interaction (source APP or SIMULATOR) or a
MovieLens interaction assigned to TRAIN/VALIDATION in the dataset version of
the pipeline run. TEST and SIMULATION MovieLens rows are the hidden "future".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.core.bulk import fetch_all
from src.recommendation.catalog import Catalog, genre_matrix
from src.recommendation.config import RecommenderConfig
from src.recommendation.features import popularity_and_novelty

EVENT_CODES = {"RATING": 0, "VIEW": 1, "CLICK": 2, "LIKE": 3, "DISLIKE": 4}
EVENT_NAMES = {v: k for k, v in EVENT_CODES.items()}
SPLIT_CODES = {"TRAIN": 0, "VALIDATION": 1, "TEST": 2, "SIMULATION": 3, "ONLINE": -1}
VISIBLE_SPLITS = ("TRAIN", "VALIDATION")


@dataclass
class InteractionData:
    interaction_id: np.ndarray
    user_id: np.ndarray
    movie_id: np.ndarray
    event: np.ndarray        # event codes (EVENT_CODES)
    rating: np.ndarray       # NaN for non-rating events
    timestamp: np.ndarray    # epoch seconds
    split: np.ndarray        # SPLIT_CODES

    def __len__(self) -> int:
        return int(self.interaction_id.size)

    def subset(self, mask: np.ndarray) -> "InteractionData":
        return InteractionData(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    def ratings_only(self) -> "InteractionData":
        return self.subset(self.event == EVENT_CODES["RATING"])

    def of_splits(self, *names: str) -> "InteractionData":
        codes = [SPLIT_CODES[n] for n in names]
        return self.subset(np.isin(self.split, codes))


def load_interactions(
    db: Session,
    dataset_id: int,
    *,
    splits: tuple[str, ...] = VISIBLE_SPLITS,
    include_online: bool = True,
    watermark: int | None = None,
) -> InteractionData:
    rows = fetch_all(
        db,
        """
        SELECT i.interaction_id, i.user_id, i.movie_id, i.event_type,
               COALESCE(i.rating::float8, 'NaN'::float8),
               EXTRACT(EPOCH FROM i.occurred_at)::bigint,
               COALESCE(di.split_type, 'ONLINE')
        FROM core.interactions i
        LEFT JOIN ml.dataset_interactions di
               ON di.interaction_id = i.interaction_id AND di.dataset_id = %(d)s
        WHERE ((i.source = 'MOVIELENS' AND di.split_type = ANY(%(splits)s))
               OR (%(online)s AND i.source <> 'MOVIELENS'))
          AND (%(wm)s::bigint IS NULL OR i.interaction_id <= %(wm)s::bigint)
        """,
        {"d": dataset_id, "splits": list(splits), "online": include_online, "wm": watermark},
    )
    n = len(rows)
    return InteractionData(
        interaction_id=np.fromiter((r[0] for r in rows), np.int64, n),
        user_id=np.fromiter((r[1] for r in rows), np.int64, n),
        movie_id=np.fromiter((r[2] for r in rows), np.int64, n),
        event=np.fromiter((EVENT_CODES[r[3]] for r in rows), np.int8, n),
        rating=np.fromiter((r[4] for r in rows), np.float64, n),
        timestamp=np.fromiter((r[5] for r in rows), np.int64, n),
        split=np.fromiter((SPLIT_CODES[r[6]] for r in rows), np.int8, n),
    )


def load_catalog_base(db: Session):
    movies = fetch_all(db, "SELECT movie_id, title, release_year FROM core.movies ORDER BY movie_id")
    genres = fetch_all(db, "SELECT genre_id, name FROM core.genres ORDER BY genre_id")
    links = fetch_all(db, "SELECT movie_id, genre_id FROM core.movie_genres")
    movie_ids = np.array([m[0] for m in movies], dtype=np.int64)
    titles = [m[1] for m in movies]
    years = np.array([np.nan if m[2] is None else float(m[2]) for m in movies])
    genre_ids = np.array([g[0] for g in genres], dtype=np.int64)
    genre_names = [g[1] for g in genres]
    return movie_ids, titles, years, genre_ids, genre_names, genre_matrix(movie_ids, genre_ids, links)


def load_catalog(db: Session, pipeline_run_id: int, cfg: RecommenderConfig) -> Catalog:
    """Catalog of the active pipeline run (+ movies added after it)."""
    movie_ids, titles, years, genre_ids, genre_names, movie_genres = load_catalog_base(db)
    stats = db.execute(
        text("SELECT stats FROM ml.pipeline_runs WHERE pipeline_run_id = :p"), {"p": pipeline_run_id}
    ).scalar_one()
    global_mean = float((stats or {}).get("global_mean", 3.58))
    n_users = int((stats or {}).get("n_users", 6040))
    max_count = float((stats or {}).get("max_rating_count", 1))

    n = movie_ids.size
    index = {int(m): i for i, m in enumerate(movie_ids)}
    rating_count = np.zeros(n, dtype=np.int64)
    rating_mean = np.full(n, np.nan)
    quality = np.full(n, global_mean)
    popularity, novelty = popularity_and_novelty(np.zeros(n), n_users, max_count)
    cf_baseline = np.full(n, np.nan)
    has_cf = np.zeros(n, dtype=bool)
    eligible = np.zeros(n, dtype=bool)
    rows = fetch_all(
        db,
        """
        SELECT movie_id, rating_count, rating_mean, bayesian_score, popularity, novelty,
               cf_baseline, has_cf_factors, is_eligible
        FROM app.movie_quality_stats WHERE pipeline_run_id = %(p)s
        """,
        {"p": pipeline_run_id},
    )
    for r in rows:
        i = index.get(int(r[0]))
        if i is None:
            continue
        rating_count[i] = r[1]
        rating_mean[i] = np.nan if r[2] is None else r[2]
        quality[i] = r[3]
        popularity[i] = r[4]
        novelty[i] = r[5]
        cf_baseline[i] = np.nan if r[6] is None else r[6]
        has_cf[i] = bool(r[7])
        eligible[i] = bool(r[8])

    g_index = {int(g): i for i, g in enumerate(genre_ids)}
    baseline = np.zeros(genre_ids.size)
    genre_rating_count = np.zeros(genre_ids.size)
    for g, count, base in fetch_all(
        db,
        "SELECT genre_id, rating_count, baseline_preference FROM app.genre_stats WHERE pipeline_run_id = %(p)s",
        {"p": pipeline_run_id},
    ):
        if int(g) in g_index:
            baseline[g_index[int(g)]] = base
            genre_rating_count[g_index[int(g)]] = count
    jaccard = np.eye(genre_ids.size)
    for a, b, sim in fetch_all(
        db,
        "SELECT genre_id, similar_genre_id, similarity FROM app.genre_similarities WHERE pipeline_run_id = %(p)s",
        {"p": pipeline_run_id},
    ):
        if int(a) in g_index and int(b) in g_index:
            jaccard[g_index[int(a)], g_index[int(b)]] = sim

    is_new = np.zeros(n, dtype=bool)
    for (movie_id,) in fetch_all(
        db,
        """
        SELECT m.movie_id FROM core.movies m, ml.pipeline_runs p
        WHERE p.pipeline_run_id = %(p)s AND m.created_at > COALESCE(p.started_at, p.created_at)
        """,
        {"p": pipeline_run_id},
    ):
        if int(movie_id) in index:
            is_new[index[int(movie_id)]] = True

    version = catalog_version(db, pipeline_run_id)
    return Catalog(
        movie_ids=movie_ids, titles=titles, release_years=years,
        genre_ids=genre_ids, genre_names=genre_names, movie_genres=movie_genres,
        rating_count=rating_count, rating_mean=rating_mean, quality=quality,
        popularity=popularity, novelty=novelty, cf_baseline=cf_baseline,
        has_cf=has_cf, eligible=eligible, global_mean=global_mean,
        genre_jaccard=jaccard, genre_baseline=baseline,
        genre_rating_count=genre_rating_count,
        pipeline_run_id=pipeline_run_id, version=version, is_new=is_new,
    )


def catalog_version(db: Session, pipeline_run_id: int) -> str:
    row = db.execute(
        text(
            """
            SELECT (SELECT COUNT(*) FROM core.movies),
                   (SELECT COALESCE(MAX(movie_id), 0) FROM core.movies),
                   (SELECT COUNT(*) FROM core.movie_genres),
                   (SELECT COALESCE(MAX(updated_at)::text, '') FROM app.movie_quality_stats
                     WHERE pipeline_run_id = :p),
                   (SELECT COUNT(*) FROM app.movie_quality_stats WHERE pipeline_run_id = :p)
            """
        ),
        {"p": pipeline_run_id},
    ).one()
    return f"{pipeline_run_id}:" + ":".join(str(v) for v in row)
