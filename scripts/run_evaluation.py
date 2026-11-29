"""Offline evaluation of M1-M4 on the TEST split of the snapshot's dataset.

Usage:
    python -m scripts.run_evaluation                          # active pipeline, 1500 users
    python -m scripts.run_evaluation --max-users 0            # all test users
    python -m scripts.run_evaluation --set ranking.gamma=0.3  # parameter experiment
"""

import argparse
import json

from src.core.database import SessionLocal
from src.recommendation.evaluation.evaluator import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline-run-id", type=int)
    parser.add_argument("--max-users", type=int, default=1500)
    parser.add_argument("--context-size", type=int, default=5)
    parser.add_argument("--new-users", type=int, default=100)
    parser.add_argument("--set", action="append", default=[], help="config override, e.g. ranking.rho=0.2")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, _, raw = item.partition("=")
        overrides[key] = json.loads(raw)
    db = SessionLocal()
    try:
        report = run_evaluation(db, pipeline_run_id=args.pipeline_run_id, max_users=args.max_users or None,
                                context_size=args.context_size, new_users=args.new_users, overrides=overrides)
    finally:
        db.close()
    metrics = report["metrics"]
    cols = ["recall_at_10", "ndcg_at_10", "candidate_recall", "intra_list_diversity", "novelty",
            "catalog_coverage", "personalization", "exploration_share", "rank_latency_ms_mean"]
    print(f"\nmodel_run_id={report['model_run_id']}  users={report['protocol']['users']}  "
          f"new_users={report['protocol']['new_users']}  leakage_warning={report['leakage_warning']}")
    print("segment".ljust(42) + "".join(c[:12].rjust(13) for c in cols))
    for key in sorted(metrics):
        print(key.ljust(42) + "".join(
            (f"{metrics[key][c]:.4f}" if c in metrics[key] else "-").rjust(13) for c in cols))


if __name__ == "__main__":
    main()
