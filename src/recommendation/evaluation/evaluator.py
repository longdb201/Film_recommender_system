"""Offline evaluation of the ablation ladder M1-M4 on the TEST split (section 7.4).

Protocol (per test user, chronological):
  * history H  = visible interactions (TRAIN + VALIDATION) of the snapshot;
  * TEST sequence T sorted by time; the first c events form the *session
    context* C (fed into the session for M3/M4, excluded for every model);
  * relevant items = remaining TEST movies rated >= 4.
New users: holdout users (never trained on) with H = {} and their earliest
SIMULATION events as context. All variants share candidates and targets.

The replay itself lives in ``protocol.evaluate`` and is shared with the
parameter study (``experiments.py``), which tunes on VALIDATION instead.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.core.config import ARTIFACT_DIR
from src.models.model_run import ModelRun
from src.recommendation.collaborative_filtering.mf import MFModel
from src.recommendation.config import RecommenderConfig
from src.recommendation.data.loaders import InteractionData, load_catalog, load_interactions
from src.recommendation.evaluation.protocol import VARIANTS, EvalWorld, UserCase, evaluate, summarize
from src.repositories.recommendation_repository import merge_neighbours

__all__ = ["VARIANTS", "run_evaluation", "build_test_world", "history_segment"]


def _load_neighbours(db: Session, pipeline_run_id: int) -> dict:
    """Same edge selection rule as the online repository (see merge_neighbours)."""
    rows = db.execute(text(
        """
        SELECT s.movie_id, s.similar_movie_id, s.similarity, s.similarity_type
        FROM app.movie_similarities s
        LEFT JOIN app.movie_quality_stats qs ON qs.pipeline_run_id = s.pipeline_run_id AND qs.movie_id = s.movie_id
        LEFT JOIN app.movie_quality_stats qt ON qt.pipeline_run_id = s.pipeline_run_id
                                            AND qt.movie_id = s.similar_movie_id
        WHERE s.pipeline_run_id = :p
          AND (s.similarity_type = 'ITEM_CF' OR NOT COALESCE(qs.has_cf_factors, FALSE)
               OR NOT COALESCE(qt.has_cf_factors, FALSE))
        """), {"p": pipeline_run_id}).all()
    return merge_neighbours(rows)


def by_user(data: InteractionData) -> dict[int, np.ndarray]:
    """Row indices of every user, sorted by (time, interaction_id)."""
    order = np.lexsort((data.interaction_id, data.timestamp, data.user_id))
    users = data.user_id[order]
    uniq, starts = np.unique(users, return_index=True)
    ends = np.append(starts[1:], users.size)
    return {int(u): order[s:e] for u, s, e in zip(uniq, starts, ends)}


def history_segment(n_history: int) -> str:
    if n_history < 50:
        return "few_interactions(<50)"
    if n_history > 200:
        return "many_interactions(>200)"
    return "medium_interactions(50-200)"


def sequence_case(user_id: int, rows: np.ndarray | None, history: InteractionData, seq: InteractionData,
                  seq_rows: np.ndarray, segment: str, cold: bool = False) -> UserCase:
    empty_i = np.zeros(0, dtype=np.int64)
    if rows is None:
        h_movies, h_events, h_ratings = empty_i, np.zeros(0, dtype=np.int8), np.zeros(0)
    else:
        h_movies, h_events, h_ratings = history.movie_id[rows], history.event[rows], history.rating[rows]
    return UserCase(user_id=int(user_id), h_movies=h_movies, h_events=h_events, h_ratings=h_ratings,
                    s_movies=seq.movie_id[seq_rows], s_ratings=seq.rating[seq_rows], s_times=seq.timestamp[seq_rows],
                    segment=segment, cold=cold)


def build_test_world(db: Session, pipeline_run_id: int, cfg: RecommenderConfig, *, max_users: int | None,
                     context_size: int, new_users: int, seed: int, log=print) -> tuple[EvalWorld, dict]:
    run = db.execute(text("SELECT dataset_id, stats, model_run_id FROM ml.pipeline_runs "
                          "WHERE pipeline_run_id = :p"), {"p": pipeline_run_id}).one()
    dataset_id, stats, model_run_id = run
    catalog = load_catalog(db, pipeline_run_id, cfg)
    path = db.execute(text("SELECT artifact_path FROM ml.model_runs WHERE model_run_id = :m"),
                      {"m": model_run_id}).scalar()
    model = MFModel.load(Path(path))
    neighbours = _load_neighbours(db, pipeline_run_id)
    history = load_interactions(db, dataset_id, include_online=False)
    test = load_interactions(db, dataset_id, splits=("TEST",), include_online=False).ratings_only()
    simulation = load_interactions(db, dataset_id, splits=("SIMULATION",), include_online=False).ratings_only()
    holdout = (db.execute(text("SELECT split_config FROM ml.dataset_versions WHERE dataset_id = :d"),
                          {"d": dataset_id}).scalar() or {}).get("holdout_user_ids", [])
    log(f"Evaluating pipeline {pipeline_run_id}: {len(history)} history, {len(test)} test ratings")

    hist_by_user, test_by_user, sim_by_user = by_user(history), by_user(test), by_user(simulation)
    rng = random.Random(seed)
    test_users = sorted(u for u, rows in test_by_user.items() if rows.size >= 2 and model.user_vector(u) is not None)
    if max_users and len(test_users) > max_users:
        test_users = sorted(rng.sample(test_users, max_users))
    cold_users = [u for u in holdout if u in sim_by_user][:new_users]

    cases = []
    for user_id in test_users:
        h_rows = hist_by_user.get(user_id)
        n_hist = 0 if h_rows is None else h_rows.size
        cases.append(sequence_case(user_id, h_rows, history, test, test_by_user[user_id], history_segment(n_hist)))
    for user_id in cold_users:
        rows = sim_by_user[user_id][:context_size + 30]
        cases.append(sequence_case(user_id, None, history, simulation, rows, "new_users(no_history)", cold=True))
    meta = {"dataset_id": int(dataset_id), "users": len(test_users), "new_users": len(cold_users),
            "leakage": int((stats or {}).get("n_online_interactions", 0))}
    return EvalWorld(catalog=catalog, model=model, neighbours=neighbours, cases=cases, meta=meta), meta


def run_evaluation(
    db: Session,
    pipeline_run_id: int | None = None,
    max_users: int | None = 1500,
    context_size: int = 5,
    new_users: int = 100,
    overrides: dict | None = None,
    seed: int = 42,
    log=print,
) -> dict:
    started = time.perf_counter()
    if pipeline_run_id is None:
        pipeline_run_id = db.execute(text("SELECT pipeline_run_id FROM ml.pipeline_runs WHERE is_active")).scalar()
    if pipeline_run_id is None:
        raise ValueError("No pipeline run to evaluate")
    parameters = db.execute(text("SELECT parameters FROM ml.pipeline_runs WHERE pipeline_run_id = :p"),
                            {"p": pipeline_run_id}).scalar()
    cfg = RecommenderConfig.from_dict(parameters).with_overrides(overrides or {})
    world, meta = build_test_world(db, pipeline_run_id, cfg, max_users=max_users, context_size=context_size,
                                   new_users=new_users, seed=seed, log=log)
    result = evaluate(world, cfg, variants=VARIANTS, context_size=context_size, log=log)
    summary = summarize(result, world.catalog.n_movies)
    leakage = meta["leakage"]
    report = {
        "pipeline_run_id": int(pipeline_run_id),
        "dataset_id": meta["dataset_id"],
        "protocol": {"context_size": context_size, "relevance": "rating >= 4", "k": 10,
                     "users": meta["users"], "new_users": meta["new_users"], "seed": seed},
        "overrides": overrides or {},
        "leakage_warning": leakage > 0,
        "online_interactions_in_snapshot": leakage,
        "metrics": summary,
        "duration_seconds": round(time.perf_counter() - started, 1),
    }
    model_run = ModelRun(model_name="evaluation", model_version=f"pipeline-{pipeline_run_id}",
                         dataset_id=meta["dataset_id"],
                         parameters={"protocol": report["protocol"], "overrides": overrides or {},
                                     "ranking": cfg.to_dict()["ranking"]},
                         metrics=report, status="COMPLETED", started_at=datetime.now(timezone.utc),
                         completed_at=datetime.now(timezone.utc))
    db.add(model_run)
    db.commit()
    out = Path(ARTIFACT_DIR) / "evaluations" / f"evaluation_{model_run.model_run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    model_run.artifact_path = str(out)
    db.commit()
    log(f"Evaluation stored as model run {model_run.model_run_id} ({report['duration_seconds']}s)")
    return {"model_run_id": model_run.model_run_id, **report}
