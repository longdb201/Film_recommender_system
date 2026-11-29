"""Final confirmation of a parameter study on TEST (used once, after tuning on VALIDATION).

1. build a clean snapshot (no online interactions, not activated) with the study's
   recommended overrides - or reuse ``--pipeline-run-id``;
2. evaluate it and the baseline snapshot (same dataset, the study's starting
   configuration) on all TEST users + the 100 real holdout users, paired;
3. store the comparison in the study report (section ``confirmation``) and register
   the tuned evaluation as a regular ``evaluation`` model run.

Usage:
    python -m scripts.confirm_parameters                       # latest study, build the tuned snapshot
    python -m scripts.confirm_parameters --study 40 --pipeline-run-id 3 --baseline-pipeline-run-id 1
"""

import argparse
import json
import time
from pathlib import Path

from sqlalchemy import text

from src.core.database import SessionLocal
from src.recommendation.config import RecommenderConfig
from src.recommendation.evaluation.evaluator import build_test_world, run_evaluation
from src.recommendation.evaluation.experiments import PAIRED_METRICS, _json_default, compact, paired, point_metrics
from src.recommendation.evaluation.protocol import VARIANTS, evaluate
from src.recommendation.pipeline.offline import run_offline_pipeline


def _study(db, study_id):
    sql = ("SELECT model_run_id, artifact_path FROM ml.model_runs WHERE model_name = 'parameter_study' "
           + ("AND model_run_id = :m" if study_id else "AND status = 'COMPLETED' ORDER BY model_run_id DESC LIMIT 1"))
    row = db.execute(text(sql), {"m": study_id}).first()
    if row is None:
        raise SystemExit("No parameter study found")
    return row.model_run_id, Path(row.artifact_path)


def _baseline_pipeline(db, config: dict) -> int:
    target = RecommenderConfig.from_dict(config).to_dict()
    rows = db.execute(text(
        "SELECT pipeline_run_id, parameters, stats FROM ml.pipeline_runs WHERE status = 'COMPLETED' "
        "ORDER BY pipeline_run_id DESC")).all()
    for pid, parameters, stats in rows:
        if int((stats or {}).get("n_online_interactions", 1)) == 0 and \
                RecommenderConfig.from_dict(parameters).to_dict() == target:
            return int(pid)
    raise SystemExit("No clean snapshot with the study's starting configuration; pass --baseline-pipeline-run-id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=int)
    parser.add_argument("--pipeline-run-id", type=int, help="existing clean snapshot with the tuned configuration")
    parser.add_argument("--baseline-pipeline-run-id", type=int)
    parser.add_argument("--set", action="append", default=[], help="extra override on top of the study, k=v (JSON)")
    args = parser.parse_args()
    started = time.perf_counter()
    db = SessionLocal()
    try:
        study_id, path = _study(db, args.study)
        report = json.loads(path.read_text(encoding="utf-8"))
        # Final configuration = original configuration + cumulative changes of all rounds.
        overrides = dict(report.get("cumulative_overrides") or report.get("recommended_overrides") or {})
        for item in args.set:
            key, _, raw = item.partition("=")
            overrides[key] = json.loads(raw)
        original = report.get("original_config") or report["current_config"]
        base_cfg = RecommenderConfig.from_dict(original)
        tuned_cfg = base_cfg.with_overrides(overrides)
        baseline_pid = args.baseline_pipeline_run_id or _baseline_pipeline(db, original)
        tuned_pid = args.pipeline_run_id or run_offline_pipeline(db, cfg=tuned_cfg, include_online=False, activate=False)
        print(f"Study {study_id}: baseline snapshot {baseline_pid}, tuned snapshot {tuned_pid}, overrides {overrides}")

        payloads, summaries = {}, {}
        for name, pid, cfg in (("baseline", baseline_pid, base_cfg), ("tuned", tuned_pid, tuned_cfg)):
            world, meta = build_test_world(db, pid, cfg, max_users=None, context_size=5, new_users=100, seed=42)
            result = evaluate(world, cfg, variants=VARIANTS, context_size=5, log=print)
            payloads[name] = compact(result, [v.value for v in VARIANTS], world.catalog.n_movies)
            summaries[name] = {v.value: point_metrics(payloads[name], v.value) for v in VARIANTS}
            cold = [i for i, seg in enumerate(result.segments) if seg == "new_users(no_history)"]
            summaries[name]["users"] = meta["users"]
            summaries[name]["new_users"] = len(cold)
        diffs = {v.value: {m: paired(payloads["baseline"], payloads["tuned"], m, v.value)
                           for m in ("ndcg_at_10", "recall_at_10", "novelty", "exploration_share")}
                 for v in VARIANTS}
        tuned_eval = run_evaluation(db, pipeline_run_id=tuned_pid, max_users=None, context_size=5, new_users=100)
        report["confirmation"] = {
            "protocol": "TEST", "baseline_pipeline_run_id": baseline_pid, "tuned_pipeline_run_id": tuned_pid,
            "overrides": overrides, "baseline": summaries["baseline"], "tuned": summaries["tuned"], "diffs": diffs,
            "tuned_evaluation_model_run_id": tuned_eval["model_run_id"],
            "tuned_report_metrics": {k: v for k, v in tuned_eval["metrics"].items() if "|" not in k},
            "metrics": list(PAIRED_METRICS), "duration_seconds": round(time.perf_counter() - started, 1),
        }
        path.write_text(json.dumps(report, ensure_ascii=False, default=_json_default), encoding="utf-8")
        db.execute(text("UPDATE ml.model_runs SET metrics = jsonb_set(metrics, '{confirmation}', CAST(:c AS jsonb)) "
                        "WHERE model_run_id = :m"),
                   {"m": study_id, "c": json.dumps({"tuned_pipeline_run_id": tuned_pid,
                                                    "baseline_pipeline_run_id": baseline_pid,
                                                    "m4_ndcg_diff": diffs["M4"]["ndcg_at_10"]})})
        db.commit()
    finally:
        db.close()
    m4 = report["confirmation"]["diffs"]["M4"]["ndcg_at_10"]
    print(f"TEST M4 NDCG@10: {report['confirmation']['baseline']['M4']['ndcg_at_10']['mean']:.5f} -> "
          f"{report['confirmation']['tuned']['M4']['ndcg_at_10']['mean']:.5f} (diff {m4['mean']:+.5f}, "
          f"95% CI {m4['low']:+.5f} .. {m4['high']:+.5f})")


if __name__ == "__main__":
    main()
