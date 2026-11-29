"""Dataset Builder (section 8).

Strategy PER_USER_CHRONOLOGICAL (decision 1):
  * ``holdout_users`` MovieLens users are kept entirely for SIMULATION
    (scenario "new user": the system has never seen them).
  * For every other user, interactions are sorted by (occurred_at, id):
    the most recent ``simulation_ratio`` (30%) goes to SIMULATION and the
    remaining 70% is split chronologically 70/10/20 into
    TRAIN / VALIDATION / TEST (about 49/7/14% of the whole data).
  Each interaction belongs to exactly one split of a dataset version.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.core.bulk import copy_rows, fetch_all

SPLITS = ("TRAIN", "VALIDATION", "TEST", "SIMULATION")
TRAIN, VALIDATION, TEST, SIMULATION = range(4)


@dataclass(frozen=True)
class SplitConfig:
    simulation_ratio: float = 0.30
    train_ratio: float = 0.70
    validation_ratio: float = 0.10
    test_ratio: float = 0.20
    holdout_users: int = 100
    seed: int = 42

    def validate(self) -> None:
        if not 0 <= self.simulation_ratio < 1:
            raise ValueError("simulation_ratio must be in [0, 1)")
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError("train/validation/test ratios must sum to 1")
        if self.holdout_users < 0:
            raise ValueError("holdout_users cannot be negative")


def _round_half_up(values: np.ndarray) -> np.ndarray:
    return np.floor(values + 0.5).astype(np.int64)


def select_holdout_users(user_ids: np.ndarray, count: int, seed: int) -> np.ndarray:
    unique = np.unique(user_ids)
    if count <= 0 or unique.size == 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(unique, size=min(count, unique.size), replace=False))


def assign_splits(
    interaction_ids: np.ndarray,
    user_ids: np.ndarray,
    timestamps: np.ndarray,
    cfg: SplitConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (split codes aligned with the input, holdout user ids)."""
    cfg.validate()
    interaction_ids = np.asarray(interaction_ids, dtype=np.int64)
    user_ids = np.asarray(user_ids, dtype=np.int64)
    timestamps = np.asarray(timestamps, dtype=np.int64)

    order = np.lexsort((interaction_ids, timestamps, user_ids))
    sorted_users = user_ids[order]
    uniq, start_idx, counts = np.unique(sorted_users, return_index=True, return_counts=True)
    rank = np.arange(order.size) - np.repeat(start_idx, counts)  # 0-based position in user timeline

    n = counts.astype(np.float64)
    n_sim = _round_half_up(n * cfg.simulation_ratio)
    n_rest = counts - n_sim
    n_train = np.maximum(_round_half_up(n_rest * cfg.train_ratio), np.minimum(n_rest, 1))
    n_val = np.minimum(_round_half_up(n_rest * cfg.validation_ratio), n_rest - n_train)
    n_test = n_rest - n_train - n_val

    per_row = lambda arr: np.repeat(arr, counts)  # noqa: E731
    t_train, t_val, t_test = per_row(n_train), per_row(n_train + n_val), per_row(n_train + n_val + n_test)
    codes_sorted = np.full(order.size, SIMULATION, dtype=np.int8)
    codes_sorted[rank < t_test] = TEST
    codes_sorted[rank < t_val] = VALIDATION
    codes_sorted[rank < t_train] = TRAIN

    holdout = select_holdout_users(uniq, cfg.holdout_users, cfg.seed)
    if holdout.size:
        codes_sorted[np.isin(sorted_users, holdout)] = SIMULATION

    codes = np.empty(order.size, dtype=np.int8)
    codes[order] = codes_sorted
    return codes, holdout


def build_dataset_version(
    db: Session,
    *,
    version_name: str,
    cfg: SplitConfig = SplitConfig(),
    source_name: str = "MovieLens 1M",
    replace_existing: bool = False,
    log=print,
) -> dict:
    """Create ml.dataset_versions + ml.dataset_interactions for MOVIELENS ratings."""
    existing = db.execute(
        text("SELECT dataset_id FROM ml.dataset_versions WHERE version_name = :v"),
        {"v": version_name},
    ).scalar()
    if existing is not None:
        if not replace_existing:
            raise ValueError(f"Dataset version {version_name!r} already exists")
        used = db.execute(
            text("SELECT COUNT(*) FROM ml.pipeline_runs WHERE dataset_id = :d"), {"d": existing}
        ).scalar()
        if used:
            raise ValueError(f"Dataset version {version_name!r} is used by pipeline runs")
        db.execute(text("DELETE FROM ml.dataset_versions WHERE dataset_id = :d"), {"d": existing})

    rows = fetch_all(
        db,
        """
        SELECT interaction_id, user_id, EXTRACT(EPOCH FROM occurred_at)::bigint
        FROM core.interactions
        WHERE source = 'MOVIELENS'
        """,
    )
    if not rows:
        raise ValueError("No MOVIELENS interactions found; import MovieLens first")
    ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
    users = np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows))
    stamps = np.fromiter((r[2] for r in rows), dtype=np.int64, count=len(rows))
    codes, holdout = assign_splits(ids, users, stamps, cfg)

    counts = {SPLITS[c]: int((codes == c).sum()) for c in range(4)}
    total = int(codes.size)
    split_config = {
        **asdict(cfg),
        "effective_ratios": {k: round(v / total, 4) for k, v in counts.items()},
        "counts": counts,
        "holdout_user_ids": [int(u) for u in holdout],
        "ordering": "per user by (occurred_at, interaction_id); TRAIN < VALIDATION < TEST < SIMULATION",
    }
    dataset_id = db.execute(
        text(
            """
            INSERT INTO ml.dataset_versions(version_name, source_name, split_strategy, split_config)
            VALUES (:v, :s, 'PER_USER_CHRONOLOGICAL', CAST(:cfg AS jsonb))
            RETURNING dataset_id
            """
        ),
        {"v": version_name, "s": source_name, "cfg": json.dumps(split_config)},
    ).scalar_one()

    inserted = copy_rows(
        db,
        "ml.dataset_interactions",
        ("dataset_id", "interaction_id", "split_type"),
        ((dataset_id, int(i), SPLITS[int(c)]) for i, c in zip(ids, codes)),
    )
    log(f"Dataset {version_name} (id={dataset_id}): {inserted} interactions {counts}")
    return {"dataset_id": int(dataset_id), "counts": counts, "holdout_users": int(holdout.size)}

