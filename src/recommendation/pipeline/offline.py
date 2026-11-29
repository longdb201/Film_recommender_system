"""Offline Processing (section 5.1).

build_offline_state() is pure computation (also reused by evaluation);
run_offline_pipeline() records versions, persists results and activates.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.core.config import ARTIFACT_DIR
from src.models.model_run import ModelRun
from src.models.pipeline_run import PipelineRun
from src.recommendation.candidate_generation.generator import CF, COLD_START, build_generation
from src.recommendation.catalog import Catalog
from src.recommendation.collaborative_filtering.mf import MFModel, train_mf
from src.recommendation.config import RecommenderConfig
from src.recommendation.data.loaders import (
    EVENT_CODES,
    EVENT_NAMES,
    InteractionData,
    load_catalog_base,
    load_interactions,
)
from src.recommendation.features import (
    SimilarityEdges,
    compute_quality,
    content_similarities,
    genre_jaccard,
    genre_statistics,
    item_cf_similarities,
)
from src.recommendation.profiles import compute_profiles_bulk, profile_from_rows
from src.recommendation.signals import EXCLUDING_EVENTS, long_term_signal
from src.recommendation.pipeline import persistence

PIPELINE_VERSION = "two-pool-hybrid-v1"


@dataclass
class OfflineState:
    catalog: Catalog
    model: MFModel
    best_iteration: int
    visible: InteractionData
    profile_users: np.ndarray
    profiles: tuple            # raw, smoothed, counts, confidence, status
    genre_stats: dict
    item_cf_edges: SimilarityEdges
    content_edges: SimilarityEdges
    rating_mean_known: np.ndarray
    stats: dict


def long_term_signals(data: InteractionData, cfg: RecommenderConfig) -> np.ndarray:
    out = np.empty(len(data))
    for i, (event, rating) in enumerate(zip(data.event, data.rating)):
        out[i] = long_term_signal(EVENT_NAMES[int(event)], None if np.isnan(rating) else rating, cfg.signals)
    return out


def excluding_mask(data: InteractionData) -> np.ndarray:
    codes = [EVENT_CODES[e] for e in EXCLUDING_EVENTS]
    return np.isin(data.event, codes)


def load_onboarding(db: Session, user_ids: np.ndarray, genre_ids: np.ndarray) -> np.ndarray:
    rows = db.execute(text("SELECT user_id, genre_id FROM app.user_genre_preferences")).all()
    matrix = np.zeros((user_ids.size, genre_ids.size), dtype=bool)
    u_index = {int(u): i for i, u in enumerate(user_ids)}
    g_index = {int(g): i for i, g in enumerate(genre_ids)}
    for user_id, genre_id in rows:
        if int(user_id) in u_index and int(genre_id) in g_index:
            matrix[u_index[int(user_id)], g_index[int(genre_id)]] = True
    return matrix


def build_offline_state(
    db: Session,
    dataset_id: int,
    cfg: RecommenderConfig,
    *,
    include_online: bool = True,
    watermark: int | None = None,
    log=print,
) -> OfflineState:
    t0 = time.perf_counter()
    movie_ids, titles, years, genre_ids, genre_names, movie_genres = load_catalog_base(db)
    visible = load_interactions(db, dataset_id, include_online=include_online, watermark=watermark)
    log(f"Loaded {len(visible)} visible interactions, {movie_ids.size} movies "
        f"({time.perf_counter() - t0:.1f}s)")

    ratings = visible.ratings_only()
    movie_index = {int(m): i for i, m in enumerate(movie_ids)}
    rating_pos = np.array([movie_index[int(m)] for m in ratings.movie_id], dtype=np.int64)
    users_all = np.unique(visible.user_id)
    user_index = {int(u): i for i, u in enumerate(users_all)}
    rating_user_pos = np.array([user_index[int(u)] for u in ratings.user_id], dtype=np.int64)

    # 1. Collaborative Filtering (SVD / MF).
    t1 = time.perf_counter()
    train_mask = ratings.split != 1  # everything visible except VALIDATION
    val_mask = ratings.split == 1
    best_iteration = cfg.cf.iterations
    if cfg.cf.early_stopping and val_mask.any():
        log("Training MF on TRAIN (early stopping on VALIDATION)...")
        model, best_iteration = train_mf(
            ratings.user_id[train_mask], ratings.movie_id[train_mask], ratings.rating[train_mask],
            cfg.cf, validation=(ratings.user_id[val_mask], ratings.movie_id[val_mask], ratings.rating[val_mask]),
            log=log,
        )
        validation_history = model.history
        if cfg.cf.refit_on_validation:
            log(f"Refitting on TRAIN + VALIDATION for {best_iteration} iterations...")
            model, _ = train_mf(ratings.user_id, ratings.movie_id, ratings.rating, cfg.cf,
                                iterations=best_iteration, log=log)
            model.history = validation_history + [{"refit_iterations": best_iteration}]
    else:
        model, _ = train_mf(ratings.user_id, ratings.movie_id, ratings.rating, cfg.cf, log=log)
    log(f"MF trained: {model.user_ids.size} users x {model.item_ids.size} items "
        f"({time.perf_counter() - t1:.1f}s)")

    # 2. Movie quality, popularity, novelty.
    quality = compute_quality(rating_pos, ratings.rating, movie_ids.size, users_all.size, cfg.quality)
    cf_baseline = np.full(movie_ids.size, np.nan)
    item_pos = np.array([movie_index.get(int(m), -1) for m in model.item_ids])
    valid = item_pos >= 0
    cf_baseline[item_pos[valid]] = model.global_mean + model.item_bias[valid]
    has_cf = np.isfinite(cf_baseline)

    # 3. Genres: statistics, P_0(g), Jaccard similarity.
    f_ratings = (ratings.rating - 3.0) / 2.0
    gstats = genre_statistics(movie_genres, rating_pos, ratings.rating, f_ratings)
    jaccard = genre_jaccard(movie_genres)

    catalog = Catalog(
        movie_ids=movie_ids, titles=titles, release_years=years,
        genre_ids=genre_ids, genre_names=genre_names, movie_genres=movie_genres,
        rating_count=quality.rating_count, rating_mean=quality.rating_mean,
        quality=quality.quality, popularity=quality.popularity, novelty=quality.novelty,
        cf_baseline=cf_baseline, has_cf=has_cf, eligible=quality.eligible,
        global_mean=quality.global_mean, genre_jaccard=jaccard,
        genre_baseline=gstats["baseline_preference"],
        genre_rating_count=gstats["rating_count"].astype(np.float64),
    )

    # 4. Movie similarities.
    t2 = time.perf_counter()
    item_cf_edges = item_cf_similarities(
        rating_user_pos, rating_pos, ratings.rating, users_all.size, movie_ids.size, cfg.similarity
    )
    content_edges = content_similarities(movie_genres, years, catalog.popularity, cfg.similarity)
    log(f"Similarities: {len(item_cf_edges)} ITEM_CF + {len(content_edges)} CONTENT edges "
        f"({time.perf_counter() - t2:.1f}s)")

    # 5. Long-term genre profiles of every user with visible interactions.
    signals = long_term_signals(visible, cfg)
    v_movie_pos = np.array([movie_index[int(m)] for m in visible.movie_id], dtype=np.int64)
    v_user_pos = np.array([user_index[int(u)] for u in visible.user_id], dtype=np.int64)
    onboarding = load_onboarding(db, users_all, genre_ids)
    profiles = compute_profiles_bulk(
        v_user_pos, v_movie_pos, signals, movie_genres, users_all.size,
        catalog.genre_baseline, cfg.profile, onboarding if onboarding.any() else None,
    )

    stats = {
        "global_mean": quality.global_mean,
        "n_users": int(users_all.size),
        "n_movies": int(movie_ids.size),
        "n_visible_interactions": int(len(visible)),
        "n_ratings": int(len(ratings)),
        "n_online_interactions": int((visible.split == -1).sum()),
        "max_rating_count": int(quality.rating_count.max()) if quality.rating_count.size else 0,
        "eligible_movies": int(quality.eligible.sum()),
        "movies_with_factors": int(has_cf.sum()),
        "best_iteration": int(best_iteration),
        "mf_history": model.history,
    }
    return OfflineState(
        catalog=catalog, model=model, best_iteration=best_iteration, visible=visible,
        profile_users=users_all, profiles=profiles, genre_stats=gstats,
        item_cf_edges=item_cf_edges, content_edges=content_edges,
        rating_mean_known=quality.rating_mean, stats=stats,
    )


def generate_all_candidates(
    db: Session,
    pipeline_run_id: int,
    state: OfflineState,
    cfg: RecommenderConfig,
    log=print,
    batch_users: int = 500,
) -> dict:
    catalog, model, visible = state.catalog, state.model, state.visible
    raw, smoothed, counts, conf, status = state.profiles
    movie_index = catalog.movie_index
    excl = excluding_mask(visible)
    order = np.argsort(visible.user_id, kind="stable")
    sorted_users = visible.user_id[order]
    bounds = np.searchsorted(sorted_users, state.profile_users, side="left")
    ends = np.searchsorted(sorted_users, state.profile_users, side="right")
    is_rating = visible.event == EVENT_CODES["RATING"]

    totals = {"users": 0, "CF": 0, "COLD_START": 0, "preference": 0, "exploration": 0}
    batch: list = []
    t0 = time.perf_counter()
    for u, user_id in enumerate(state.profile_users):
        rows = order[bounds[u]:ends[u]]
        excluded = np.zeros(catalog.n_movies, dtype=bool)
        excluded[[movie_index[int(m)] for m in visible.movie_id[rows[excl[rows]]]]] = True
        profile = profile_from_rows(raw[u], smoothed[u], counts[u], conf[u], status[u])
        vector = model.user_vector(int(user_id))
        if vector is not None:
            gen = build_generation(catalog=catalog, model=model, profile=profile, excluded=excluded,
                                   cfg=cfg, strategy=CF, user_bias=vector[0], user_factors=vector[1])
        else:
            gen = build_generation(catalog=catalog, model=model, profile=profile, excluded=excluded,
                                   cfg=cfg, strategy=COLD_START)
        batch.append((int(user_id), gen, int(rows.size), int(is_rating[rows].sum())))
        totals["users"] += 1
        totals[gen.strategy] += 1
        totals["preference"] += len(gen.preference)
        totals["exploration"] += len(gen.exploration)
        if len(batch) >= batch_users:
            persistence.write_generations(db, pipeline_run_id, catalog, batch, "OFFLINE")
            batch = []
            log(f"  candidates: {totals['users']}/{state.profile_users.size} users "
                f"({time.perf_counter() - t0:.0f}s)")
    if batch:
        persistence.write_generations(db, pipeline_run_id, catalog, batch, "OFFLINE")
    totals["avg_preference"] = totals["preference"] / max(totals["users"], 1)
    totals["avg_exploration"] = totals["exploration"] / max(totals["users"], 1)
    return totals


def persist_offline_state(db: Session, pipeline_run_id: int, state: OfflineState, cfg: RecommenderConfig, log=print) -> dict:
    catalog = state.catalog
    persistence.write_quality(db, pipeline_run_id, catalog, state.rating_mean_known)
    persistence.write_genre_tables(db, pipeline_run_id, catalog, state.genre_stats)
    persistence.write_similarities(db, pipeline_run_id, catalog, state.item_cf_edges, "ITEM_CF")
    persistence.write_similarities(db, pipeline_run_id, catalog, state.content_edges, "CONTENT")
    raw, smoothed, counts, conf, status = state.profiles
    persistence.write_profiles_bulk(db, pipeline_run_id, state.profile_users, catalog.genre_ids,
                                    raw, smoothed, counts, conf, status)
    log("Catalog features and profiles written; generating candidate pools...")
    return generate_all_candidates(db, pipeline_run_id, state, cfg, log=log)


def activate_pipeline(db: Session, pipeline_run_id: int) -> None:
    """Atomically switch the active snapshot (single transaction)."""
    run = db.get(PipelineRun, pipeline_run_id)
    if run is None or run.status != "COMPLETED":
        raise ValueError("Only COMPLETED pipeline runs can be activated")
    db.execute(text("UPDATE ml.pipeline_runs SET is_active = FALSE WHERE is_active"))
    db.execute(
        text("UPDATE ml.pipeline_runs SET is_active = TRUE, activated_at = NOW() WHERE pipeline_run_id = :p"),
        {"p": pipeline_run_id},
    )
    db.commit()


def latest_dataset_id(db: Session) -> int:
    dataset_id = db.execute(text(
        "SELECT dataset_id FROM ml.dataset_versions WHERE split_strategy = 'PER_USER_CHRONOLOGICAL' "
        "ORDER BY dataset_id DESC LIMIT 1"
    )).scalar()
    if dataset_id is None:
        raise ValueError("No PER_USER_CHRONOLOGICAL dataset version; run scripts.build_dataset first")
    return int(dataset_id)


def run_offline_pipeline(
    db: Session,
    *,
    dataset_id: int | None = None,
    cfg: RecommenderConfig | None = None,
    include_online: bool = True,
    activate: bool = True,
    log=print,
) -> int:
    cfg = cfg or RecommenderConfig()
    dataset_id = dataset_id or latest_dataset_id(db)
    now = datetime.now(timezone.utc)
    watermark = db.execute(text("SELECT COALESCE(MAX(interaction_id), 0) FROM core.interactions")).scalar()

    model_run = ModelRun(model_name="svd_als", model_version=f"svd-k{cfg.cf.factors}",
                         dataset_id=dataset_id, parameters=cfg.cf.__dict__.copy(),
                         metrics={}, status="RUNNING", started_at=now)
    db.add(model_run)
    db.flush()
    run = PipelineRun(dataset_id=dataset_id, model_run_id=model_run.model_run_id,
                      pipeline_version=PIPELINE_VERSION, status="RUNNING",
                      include_online_interactions=include_online, interaction_watermark=watermark,
                      parameters=cfg.to_dict(), stats={}, started_at=now)
    db.add(run)
    db.commit()
    pipeline_run_id, model_run_id = run.pipeline_run_id, model_run.model_run_id
    log(f"Pipeline run {pipeline_run_id} (model run {model_run_id}) on dataset {dataset_id}")

    try:
        t0 = time.perf_counter()
        state = build_offline_state(db, dataset_id, cfg, include_online=include_online,
                                    watermark=watermark, log=log)
        artifact_dir = Path(ARTIFACT_DIR) / "pipeline_runs" / str(pipeline_run_id)
        model_path = state.model.save(artifact_dir / "svd_model.npz")
        (artifact_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

        history = [h for h in state.model.history if "train_rmse" in h]
        model_run = db.get(ModelRun, model_run_id)
        model_run.artifact_path = str(model_path)
        model_run.metrics = {
            "best_iteration": state.best_iteration,
            "train_rmse": history[-1]["train_rmse"] if history else None,
            "validation_rmse": min((h["validation_rmse"] for h in history if "validation_rmse" in h), default=None),
            "n_users": int(state.model.user_ids.size),
            "n_items": int(state.model.item_ids.size),
        }
        model_run.status = "COMPLETED"
        model_run.completed_at = datetime.now(timezone.utc)
        db.commit()

        totals = persist_offline_state(db, pipeline_run_id, state, cfg, log=log)
        run = db.get(PipelineRun, pipeline_run_id)
        run.artifact_dir = str(artifact_dir)
        run.stats = {**state.stats, "candidates": totals,
                     "duration_seconds": round(time.perf_counter() - t0, 1)}
        run.status = "COMPLETED"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        log(f"Pipeline run {pipeline_run_id} completed in {time.perf_counter() - t0:.0f}s")
        if activate:
            activate_pipeline(db, pipeline_run_id)
            log(f"Pipeline run {pipeline_run_id} is now active")
        return pipeline_run_id
    except Exception as exc:
        db.rollback()
        message = f"{exc.__class__.__name__}: {exc}\n{traceback.format_exc(limit=5)}"
        for model, key in ((PipelineRun, pipeline_run_id), (ModelRun, model_run_id)):
            obj = db.get(model, key)
            if obj is not None and obj.status == "RUNNING":
                obj.status = "FAILED"
                obj.error_message = message[:4000]
                obj.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise


def cleanup_pipelines(db: Session, keep: int = 2) -> list[int]:
    """Delete inactive pipeline runs beyond the newest ``keep`` completed ones."""
    ids = list(db.execute(text(
        """
        SELECT pipeline_run_id FROM ml.pipeline_runs
        WHERE NOT is_active AND pipeline_run_id NOT IN (
            SELECT pipeline_run_id FROM ml.pipeline_runs
            WHERE status = 'COMPLETED' ORDER BY pipeline_run_id DESC LIMIT :keep)
        """
    ), {"keep": keep}).scalars())
    for pid in ids:
        db.execute(text("DELETE FROM ml.pipeline_runs WHERE pipeline_run_id = :p"), {"p": pid})
        db.commit()
    return ids
