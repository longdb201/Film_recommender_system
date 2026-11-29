"""In-memory tuning worlds for the parameter study (VALIDATION protocol).

The production snapshot is trained on TRAIN + VALIDATION and evaluated on TEST.
Choosing parameters on TEST would bias the reported results, so the study
builds the same state one step earlier in time:

  * MF trained on TRAIN only (early stopping on VALIDATION, no refit);
  * movie quality, genre statistics, ITEM_CF / CONTENT neighbours and user
    profiles computed from TRAIN only;
  * sequence (session context, then targets) = the user's VALIDATION ratings.

Two cold-start populations are carved out of TRAIN so they are never trained on:
  * ``new_users`` random users ("simulated new users"): their TRAIN+VALIDATION
    ratings form new-user sequences (TEST and the 100 real holdout users stay
    untouched for the final report);
  * optionally ``new_movies`` mid-popularity movies ("simulated new movies"):
    all their TRAIN ratings are removed, so they enter the world without
    latent factors exactly like a movie added after the snapshot.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
from sqlalchemy.orm import Session

from src.recommendation.catalog import Catalog
from src.recommendation.collaborative_filtering.mf import MFModel, train_mf
from src.recommendation.config import CFConfig, QualityConfig, RecommenderConfig, SimilarityConfig
from src.recommendation.data.loaders import InteractionData, load_catalog_base, load_interactions
from src.recommendation.evaluation.evaluator import by_user, history_segment
from src.recommendation.evaluation.protocol import EvalWorld, UserCase
from src.recommendation.features import (
    SimilarityEdges,
    bayesian_average,
    compute_quality,
    content_similarities,
    genre_jaccard,
    genre_statistics,
    item_cf_dense,
    item_cf_edges_from_dense,
)
from src.repositories.recommendation_repository import merge_neighbours

NEW_USERS_SEGMENT = "new_users(no_history)"


@dataclass
class TuningResources:
    """Raw material of a tuning world, kept in the main process."""

    dataset_id: int
    train: InteractionData                 # interactions the world is trained on
    validation: InteractionData            # VALIDATION ratings of known users
    new_user_rows: dict[int, np.ndarray]    # simulated new user -> rows of ``sequences`` (chronological)
    sequences: InteractionData             # TRAIN + VALIDATION ratings of simulated new users
    new_movies: np.ndarray                 # simulated new movie ids
    best_iteration: int
    mf_history: list[dict]
    n_train_users: int
    dense: tuple[np.ndarray, np.ndarray] | None = None   # (adjusted cosine, co-rating counts)
    test: InteractionData | None = None    # TEST ratings: only for the refit check of the MF study
    timings: dict = field(default_factory=dict)


def _positions(lookup: dict[int, int], ids: np.ndarray) -> np.ndarray:
    return np.fromiter((lookup[int(i)] for i in ids), dtype=np.int64, count=len(ids))


def neighbours_from_edges(catalog: Catalog, item_edges: SimilarityEdges, content_edges: SimilarityEdges) -> dict:
    """Online selection rule: ITEM_CF always, CONTENT only next to a movie without factors."""
    ids = catalog.movie_ids
    rows = [(int(ids[s]), int(ids[t]), float(v), "ITEM_CF")
            for s, t, v in zip(item_edges.source, item_edges.target, item_edges.similarity)]
    has = catalog.has_cf
    keep = ~has[content_edges.source] | ~has[content_edges.target]
    rows += [(int(ids[s]), int(ids[t]), float(v), "CONTENT")
             for s, t, v in zip(content_edges.source[keep], content_edges.target[keep],
                                content_edges.similarity[keep])]
    return merge_neighbours(rows)


def catalog_with_model(catalog: Catalog, model: MFModel) -> Catalog:
    cf_baseline = np.full(catalog.n_movies, np.nan)
    pos = catalog.positions(model.item_ids)
    ok = pos >= 0
    cf_baseline[pos[ok]] = model.global_mean + model.item_bias[ok]
    return replace(catalog, cf_baseline=cf_baseline, has_cf=np.isfinite(cf_baseline))


def catalog_with_quality(catalog: Catalog, qcfg: QualityConfig) -> Catalog:
    """Recompute Q(i) and the quality gate for another QualityConfig."""
    quality = bayesian_average(catalog.rating_count, catalog.rating_mean, catalog.global_mean, qcfg.bayes_m)
    eligible = (catalog.rating_count >= qcfg.min_ratings_eligible) & (quality >= qcfg.min_quality_eligible)
    return replace(catalog, quality=quality, eligible=eligible)


def build_tuning_world(
    db: Session,
    dataset_id: int,
    cfg: RecommenderConfig,
    *,
    new_users: int = 1000,
    new_movies: int = 0,
    seed: int = 42,
    keep_dense: bool = True,
    with_test: bool = False,
    log=print,
) -> tuple[EvalWorld, TuningResources]:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    movie_ids, titles, years, genre_ids, genre_names, movie_genres = load_catalog_base(db)
    data = load_interactions(db, dataset_id, splits=("TRAIN", "VALIDATION"), include_online=False).ratings_only()
    rng = np.random.default_rng(seed)
    users = np.unique(data.user_id)
    sim_users = np.sort(rng.choice(users, size=min(new_users, users.size // 5), replace=False))
    is_sim_user = np.isin(data.user_id, sim_users)
    is_train = data.split == 0

    # Simulated new movies: mid-popularity movies (20..300 TRAIN ratings), all their ratings removed.
    sim_movies = np.zeros(0, dtype=np.int64)
    if new_movies:
        counts = np.bincount(np.searchsorted(movie_ids, data.movie_id[is_train & ~is_sim_user]),
                             minlength=movie_ids.size)
        pool = movie_ids[(counts >= 20) & (counts <= 300)]
        sim_movies = np.sort(rng.choice(pool, size=min(new_movies, pool.size), replace=False))
    is_sim_movie = np.isin(data.movie_id, sim_movies)

    train = data.subset(is_train & ~is_sim_user & ~is_sim_movie)
    validation = data.subset((data.split == 1) & ~is_sim_user)
    sequences = data.subset(is_sim_user)
    log(f"Tuning world: {len(train)} TRAIN ratings, {len(validation)} VALIDATION ratings, "
        f"{sim_users.size} simulated new users, {sim_movies.size} simulated new movies")

    # 1. MF on TRAIN with early stopping on VALIDATION (no refit: VALIDATION stays unseen).
    t1 = time.perf_counter()
    model, best_iteration = train_mf(
        train.user_id, train.movie_id, train.rating, cfg.cf,
        validation=(validation.user_id, validation.movie_id, validation.rating), log=log)
    timings["mf_seconds"] = round(time.perf_counter() - t1, 1)

    # 2. Catalog features from TRAIN.
    movie_index = {int(m): i for i, m in enumerate(movie_ids)}
    train_users = np.unique(train.user_id)
    user_index = {int(u): i for i, u in enumerate(train_users)}
    rating_pos = _positions(movie_index, train.movie_id)
    rating_user_pos = _positions(user_index, train.user_id)
    quality = compute_quality(rating_pos, train.rating, movie_ids.size, train_users.size, cfg.quality)
    f_ratings = (train.rating - 3.0) / 2.0
    gstats = genre_statistics(movie_genres, rating_pos, train.rating, f_ratings)
    is_new = np.isin(movie_ids, sim_movies)
    catalog = Catalog(
        movie_ids=movie_ids, titles=titles, release_years=years,
        genre_ids=genre_ids, genre_names=genre_names, movie_genres=movie_genres,
        rating_count=quality.rating_count, rating_mean=quality.rating_mean,
        quality=quality.quality, popularity=quality.popularity, novelty=quality.novelty,
        cf_baseline=np.full(movie_ids.size, np.nan), has_cf=np.zeros(movie_ids.size, dtype=bool),
        eligible=quality.eligible, global_mean=quality.global_mean, genre_jaccard=genre_jaccard(movie_genres),
        genre_baseline=gstats["baseline_preference"], genre_rating_count=gstats["rating_count"].astype(np.float64),
        is_new=is_new,
    )
    catalog = catalog_with_model(catalog, model)

    # 3. Neighbours (dense ITEM_CF kept for the similarity sweeps).
    t2 = time.perf_counter()
    raw, common = item_cf_dense(rating_user_pos, rating_pos, train.rating, train_users.size, movie_ids.size)
    item_edges = item_cf_edges_from_dense(raw, common, cfg.similarity)
    content_edges = content_similarities(movie_genres, years, catalog.popularity, cfg.similarity)
    neighbours = neighbours_from_edges(catalog, item_edges, content_edges)
    timings["similarity_seconds"] = round(time.perf_counter() - t2, 1)
    log(f"Neighbours: {len(item_edges)} ITEM_CF + {len(content_edges)} CONTENT edges "
        f"({timings['similarity_seconds']}s)")

    # 4. Cases: VALIDATION sequences of known users, then simulated new users.
    train_by_user, val_by_user, seq_by_user = by_user(train), by_user(validation), by_user(sequences)
    cases: list[UserCase] = []
    for user_id, v_rows in val_by_user.items():
        if v_rows.size < 2 or model.user_vector(user_id) is None:
            continue
        h_rows = train_by_user.get(user_id, np.zeros(0, dtype=np.int64))
        cases.append(UserCase(
            user_id=user_id, h_movies=train.movie_id[h_rows], h_events=train.event[h_rows],
            h_ratings=train.rating[h_rows], s_movies=validation.movie_id[v_rows],
            s_ratings=validation.rating[v_rows], s_times=validation.timestamp[v_rows],
            segment=history_segment(int(h_rows.size))))
    empty_i, empty_e, empty_f = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8), np.zeros(0)
    for user_id, rows in seq_by_user.items():
        head = rows[:35]
        cases.append(UserCase(
            user_id=user_id, h_movies=empty_i, h_events=empty_e, h_ratings=empty_f,
            s_movies=sequences.movie_id[head], s_ratings=sequences.rating[head], s_times=sequences.timestamp[head],
            segment=NEW_USERS_SEGMENT, cold=True))

    world = EvalWorld(catalog=catalog, model=model, neighbours=neighbours, cases=cases,
                      include_new_items=bool(sim_movies.size),
                      meta={"protocol": "VALIDATION", "dataset_id": int(dataset_id), "seed": seed,
                            "train_ratings": int(len(train)), "validation_ratings": int(len(validation)),
                            "simulated_new_users": int(sim_users.size), "simulated_new_movies": int(sim_movies.size),
                            "best_iteration": int(best_iteration)})
    timings["total_seconds"] = round(time.perf_counter() - t0, 1)
    test = None
    if with_test:
        test = load_interactions(db, dataset_id, splits=("TEST",), include_online=False).ratings_only()
        test = test.subset(~np.isin(test.user_id, sim_users))
    resources = TuningResources(
        dataset_id=int(dataset_id), train=train, validation=validation, new_user_rows=seq_by_user,
        sequences=sequences, new_movies=sim_movies, best_iteration=int(best_iteration),
        mf_history=list(model.history), n_train_users=int(train_users.size),
        dense=(raw, common) if keep_dense else None, test=test, timings=timings)
    if not keep_dense:
        del raw, common
    log(f"Tuning world ready: {len(cases)} cases ({timings['total_seconds']}s)")
    return world, resources


def world_with_neighbours(world: EvalWorld, resources: TuningResources, scfg: SimilarityConfig) -> EvalWorld:
    if resources.dense is None:
        raise ValueError("Dense ITEM_CF matrices were not kept")
    raw, common = resources.dense
    item_edges = item_cf_edges_from_dense(raw, common, scfg)
    catalog = world.catalog
    content_edges = content_similarities(catalog.movie_genres, catalog.release_years, catalog.popularity, scfg)
    return replace(world, neighbours=neighbours_from_edges(catalog, item_edges, content_edges))


def world_with_model(world: EvalWorld, model: MFModel) -> EvalWorld:
    return replace(world, model=model, catalog=catalog_with_model(world.catalog, model))


def train_world_model(resources: TuningResources, cf: CFConfig) -> tuple[MFModel, int]:
    train, validation = resources.train, resources.validation
    return train_mf(train.user_id, train.movie_id, train.rating, cf,
                    validation=(validation.user_id, validation.movie_id, validation.rating))


def squared_errors(model: MFModel, data: InteractionData) -> np.ndarray:
    """Per-rating squared error of the clipped prediction (unknown user/item -> biases only)."""
    users = np.fromiter((model.user_index.get(int(u), -1) for u in data.user_id), dtype=np.int64, count=len(data))
    items = np.fromiter((model.item_index.get(int(m), -1) for m in data.movie_id), dtype=np.int64, count=len(data))
    pred = np.full(len(data), model.global_mean)
    ku, ki = users >= 0, items >= 0
    pred[ku] += model.user_bias[users[ku]]
    pred[ki] += model.item_bias[items[ki]]
    both = ku & ki
    pred[both] += np.einsum("ij,ij->i", model.user_factors[users[both]], model.item_factors[items[both]])
    pred = np.clip(pred, 0.5, 5.0)
    return (pred - data.rating) ** 2
