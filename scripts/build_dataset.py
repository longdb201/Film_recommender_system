"""Build a versioned dataset split (PER_USER_CHRONOLOGICAL).

Usage:
    python -m scripts.build_dataset --version ml1m-v2
    python -m scripts.build_dataset --version ml1m-v2 --replace --holdout-users 100
"""

import argparse

from src.core.database import SessionLocal
from src.recommendation.data.dataset_builder import SplitConfig, build_dataset_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="ml1m-v2")
    parser.add_argument("--simulation-ratio", type=float, default=0.30)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--holdout-users", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace", action="store_true", help="replace an unused version with the same name")
    args = parser.parse_args()

    cfg = SplitConfig(
        simulation_ratio=args.simulation_ratio,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        holdout_users=args.holdout_users,
        seed=args.seed,
    )
    db = SessionLocal()
    try:
        result = build_dataset_version(db, version_name=args.version, cfg=cfg, replace_existing=args.replace)
        db.commit()
        print(result)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
