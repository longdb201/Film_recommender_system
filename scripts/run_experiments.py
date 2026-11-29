"""Parameter study on the VALIDATION protocol: experimental evidence for every parameter.

The study is stored as ml.model_runs (model_name = parameter_study) and
artifacts/experiments/parameter_study_<id>.json; the admin page
"Thực nghiệm tham số" visualises the latest one.

Usage:
    python -m scripts.run_experiments                                  # full study (about 1 hour)
    python -m scripts.run_experiments --sample 300 --workers 1 \\
        --only ranking.rho --skip-mf --no-save --output out.json       # quick check of one sweep
"""

import argparse
import json
import sys
import time
from pathlib import Path

from sqlalchemy import text

from src.core.database import SessionLocal
from src.recommendation.evaluation.experiments import _json_default, run_parameter_study, save_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-id", type=int)
    parser.add_argument("--sample", type=int, default=2500, help="known-user VALIDATION cases per sweep point")
    parser.add_argument("--workers", type=int, default=2, help="parallel worker processes")
    parser.add_argument("--only", action="append", default=[],
                        help="sweep key or group to run (repeatable); 'background' and 'cf' select the special/MF studies")
    parser.add_argument("--skip-mf", action="store_true", help="skip the MF hyper-parameter grid")
    parser.add_argument("--no-save", action="store_true", help="do not store the study in the database")
    parser.add_argument("--output", help="also write the report JSON to this path")
    parser.add_argument("--base-from", type=int, help="start from the cumulative changes of this study (next round)")
    parser.add_argument("--base", action="append", default=[], help="extra starting override k=v (JSON value)")
    parser.add_argument("--round", type=int, help="round number (default: previous study's round + 1)")
    args = parser.parse_args()

    started = time.perf_counter()
    db = SessionLocal()
    try:
        base, round_no = {}, args.round or 1
        if args.base_from:
            path = db.execute(text("SELECT artifact_path FROM ml.model_runs WHERE model_run_id = :m "
                                   "AND model_name = 'parameter_study'"), {"m": args.base_from}).scalar()
            if not path:
                raise SystemExit(f"Parameter study {args.base_from} not found")
            previous = json.loads(Path(path).read_text(encoding="utf-8"))
            base = dict(previous.get("cumulative_overrides") or previous.get("recommended_overrides") or {})
            round_no = args.round or int(previous.get("round", 1)) + 1
        for item in args.base:
            key, _, raw = item.partition("=")
            base[key] = json.loads(raw)
        report = run_parameter_study(db, dataset_id=args.dataset_id, sample=args.sample, workers=args.workers,
                                     only=args.only or None, skip_mf=args.skip_mf, base_overrides=base,
                                     round_no=round_no)
        if not args.no_save:
            save_report(db, report)
    finally:
        db.close()
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1, default=_json_default)

    out = sys.stdout
    out.write(f"\nParameter study finished in {time.perf_counter() - started:.0f}s "
              f"({report['protocol']['tasks']} tasks, failed: {report['protocol']['failed_tasks']})\n")
    for key, sweep in report["sweeps"].items():
        if "decision" not in sweep:
            out.write(f"  {key:42s} ERROR {sweep.get('error')}\n")
            continue
        d = sweep["decision"]
        out.write(f"  {key:42s} {d['verdict']:6s} {d['selected_label']}\n")
    for key, item in (report.get("special") or {}).items():
        out.write(f"  {key:42s} {item.get('verdict', '-'):6s} {item.get('threshold', '')}\n")
    if report.get("mf") and report["mf"].get("decision"):
        d = report["mf"]["decision"]
        out.write(f"  {'cf.factors / cf.reg':42s} {d['verdict']:6s} k={d['selected']['factors']} "
                  f"reg={d['selected']['reg']} (rmse {d['selected']['rmse']})\n")
    out.write(f"Recommended overrides: {json.dumps(report['recommended_overrides'])}\n")


if __name__ == "__main__":
    main()
