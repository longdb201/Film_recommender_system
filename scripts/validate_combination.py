"""Check the combined recommended changes of a parameter study on VALIDATION (paired, all cases).

One-at-a-time sweeps do not see interactions between parameters; this step evaluates
all recommended overrides together against the starting configuration before the
final TEST confirmation. The result is stored in the study report (section ``combined``).

Usage:
    python -m scripts.validate_combination                     # latest study, its recommended overrides
    python -m scripts.validate_combination --drop ranking.gamma --set ranking.rho=0.5
"""

import argparse
import json
from pathlib import Path

from sqlalchemy import text

from src.core.database import SessionLocal
from src.recommendation.evaluation.experiments import _json_default, validate_combination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=int)
    parser.add_argument("--drop", action="append", default=[], help="recommended override to leave out")
    parser.add_argument("--set", action="append", default=[], help="extra override k=v (JSON value)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    db = SessionLocal()
    try:
        sql = ("SELECT model_run_id, artifact_path FROM ml.model_runs WHERE model_name = 'parameter_study' "
               + ("AND model_run_id = :m" if args.study else "AND status = 'COMPLETED' ORDER BY model_run_id DESC LIMIT 1"))
        row = db.execute(text(sql), {"m": args.study}).first()
        if row is None:
            raise SystemExit("No parameter study found")
        path = Path(row.artifact_path)
        report = json.loads(path.read_text(encoding="utf-8"))
        start = report.get("cumulative_overrides") or report.get("recommended_overrides") or {}
        overrides = {k: v for k, v in start.items() if k not in args.drop}
        for item in args.set:
            key, _, raw = item.partition("=")
            overrides[key] = json.loads(raw)
        print(f"Study {row.model_run_id}: validating {overrides}")
        result = validate_combination(report, overrides, workers=args.workers)
        if not args.no_save:
            report["combined"] = result
            report["cumulative_overrides"] = overrides
            path.write_text(json.dumps(report, ensure_ascii=False, default=_json_default), encoding="utf-8")
            db.execute(text("UPDATE ml.model_runs SET parameters = jsonb_set(parameters, '{cumulative_overrides}', "
                            "CAST(:o AS jsonb)) WHERE model_run_id = :m"),
                       {"m": row.model_run_id, "o": json.dumps(overrides)})
            db.commit()
    finally:
        db.close()
    for pop, entry in result["populations"].items():
        for variant in ("M1", "M4"):
            d = entry[variant]["diff"]["ndcg_at_10"]
            b = entry[variant]["baseline"]["ndcg_at_10"]["mean"]
            c = entry[variant]["combined"]["ndcg_at_10"]["mean"]
            print(f"  {pop:6s} {variant} NDCG@10 {b:.5f} -> {c:.5f}  diff {d['mean']:+.5f} "
                  f"[{d['low']:+.5f}, {d['high']:+.5f}]  cases {entry['cases']}")


if __name__ == "__main__":
    main()
