"""Run the offline pipeline (train SVD, compute features, generate both pools).

Usage:
    python -m scripts.run_offline_pipeline                       # latest dataset, activate
    python -m scripts.run_offline_pipeline --no-online           # dataset only (for evaluation)
    python -m scripts.run_offline_pipeline --set ranking.gamma=0.2 --no-activate
    python -m scripts.run_offline_pipeline --cleanup 2           # keep 2 newest completed runs
"""

import argparse
import json

from src.core.database import SessionLocal
from src.recommendation.config import RecommenderConfig
from src.recommendation.pipeline.offline import cleanup_pipelines, run_offline_pipeline


def parse_overrides(values: list[str]) -> dict:
    overrides = {}
    for item in values or []:
        key, _, raw = item.partition("=")
        overrides[key.strip()] = json.loads(raw)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-id", type=int)
    parser.add_argument("--no-online", action="store_true", help="ignore APP/SIMULATOR interactions")
    parser.add_argument("--no-activate", action="store_true")
    parser.add_argument("--set", action="append", default=[], help="config override, e.g. cf.factors=32")
    parser.add_argument("--cleanup", type=int, help="after the run, keep only N newest completed runs")
    args = parser.parse_args()

    cfg = RecommenderConfig().with_overrides(parse_overrides(args.set))
    db = SessionLocal()
    try:
        run_id = run_offline_pipeline(
            db, dataset_id=args.dataset_id, cfg=cfg,
            include_online=not args.no_online, activate=not args.no_activate,
        )
        print(f"pipeline_run_id={run_id}")
        if args.cleanup:
            removed = cleanup_pipelines(db, keep=args.cleanup)
            print(f"Removed pipeline runs: {removed}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
