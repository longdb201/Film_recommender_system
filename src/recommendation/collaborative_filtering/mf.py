"""Biased Matrix Factorization (SVD-style) trained with ALS.

Prediction (section 4.4):   r_hat(u, i) = mu + b_u + b_i + q_i^T p_u

Training minimises the squared error with weighted-lambda regularisation of the
factors (lambda * n_u, lambda * n_i) and constant regularisation of the biases.
Each half-iteration solves a small ridge regression per user (or item), which
also gives an exact *fold-in* for users that were not part of training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.recommendation.config import CFConfig


def _group(indices: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(indices, kind="stable")
    counts = np.bincount(indices, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return order, indptr


def _solve_side(
    indptr: np.ndarray,
    other_idx: np.ndarray,
    values: np.ndarray,
    other_factors: np.ndarray,
    other_bias: np.ndarray,
    mu: float,
    reg: float,
    bias_reg: float,
    out_bias: np.ndarray,
    out_factors: np.ndarray,
) -> None:
    k = other_factors.shape[1]
    diag = np.arange(1, k + 1)
    for row in range(len(indptr) - 1):
        start, end = indptr[row], indptr[row + 1]
        n = end - start
        if n == 0:
            out_bias[row] = 0.0
            out_factors[row] = 0.0
            continue
        cols = other_idx[start:end]
        target = values[start:end] - mu - other_bias[cols]
        design = np.empty((n, k + 1))
        design[:, 0] = 1.0
        design[:, 1:] = other_factors[cols]
        gram = design.T @ design
        gram[0, 0] += bias_reg
        gram[diag, diag] += reg * n
        solution = np.linalg.solve(gram, design.T @ target)
        out_bias[row] = solution[0]
        out_factors[row] = solution[1:]


def _rmse(mu, bu, bi, P, Q, users, items, ratings) -> float:
    if len(ratings) == 0:
        return float("nan")
    pred = mu + bu[users] + bi[items] + np.einsum("ij,ij->i", P[users], Q[items])
    pred = np.clip(pred, 0.5, 5.0)
    return float(np.sqrt(np.mean((pred - ratings) ** 2)))


@dataclass
class MFModel:
    global_mean: float
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_bias: np.ndarray
    item_bias: np.ndarray
    user_factors: np.ndarray
    item_factors: np.ndarray
    reg: float
    bias_reg_user: float
    history: list[dict] = field(default_factory=list)
    _user_index: dict[int, int] | None = field(default=None, repr=False)
    _item_index: dict[int, int] | None = field(default=None, repr=False)

    @property
    def factors(self) -> int:
        return int(self.item_factors.shape[1])

    @property
    def user_index(self) -> dict[int, int]:
        if self._user_index is None:
            self._user_index = {int(u): i for i, u in enumerate(self.user_ids)}
        return self._user_index

    @property
    def item_index(self) -> dict[int, int]:
        if self._item_index is None:
            self._item_index = {int(m): i for i, m in enumerate(self.item_ids)}
        return self._item_index

    def user_vector(self, user_id: int) -> tuple[float, np.ndarray] | None:
        idx = self.user_index.get(int(user_id))
        if idx is None:
            return None
        return float(self.user_bias[idx]), self.user_factors[idx]

    def score_items(self, user_bias: float, user_factors: np.ndarray) -> np.ndarray:
        """Predicted rating for every model item (aligned with item_ids)."""
        return self.global_mean + user_bias + self.item_bias + self.item_factors @ user_factors

    def baseline_items(self, user_bias: float = 0.0) -> np.ndarray:
        """Baseline estimate mu + b_u + b_i (no interaction term)."""
        return self.global_mean + user_bias + self.item_bias

    def fold_in(self, movie_ids, ratings) -> tuple[float, np.ndarray]:
        """Solve (b_u, p_u) for a user from ratings, keeping items fixed."""
        positions, values = [], []
        for movie_id, rating in zip(movie_ids, ratings):
            idx = self.item_index.get(int(movie_id))
            if idx is not None:
                positions.append(idx)
                values.append(float(rating))
        k = self.factors
        if not positions:
            return 0.0, np.zeros(k)
        cols = np.asarray(positions, dtype=np.int64)
        target = np.asarray(values) - self.global_mean - self.item_bias[cols]
        design = np.empty((len(cols), k + 1))
        design[:, 0] = 1.0
        design[:, 1:] = self.item_factors[cols]
        gram = design.T @ design
        gram[0, 0] += self.bias_reg_user
        diag = np.arange(1, k + 1)
        gram[diag, diag] += self.reg * len(cols)
        solution = np.linalg.solve(gram, design.T @ target)
        return float(solution[0]), solution[1:]

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            global_mean=np.array([self.global_mean]),
            user_ids=self.user_ids,
            item_ids=self.item_ids,
            user_bias=self.user_bias,
            item_bias=self.item_bias,
            user_factors=self.user_factors.astype(np.float32),
            item_factors=self.item_factors.astype(np.float32),
            meta=np.array(json.dumps({
                "reg": self.reg,
                "bias_reg_user": self.bias_reg_user,
                "history": self.history,
            })),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "MFModel":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(
                global_mean=float(data["global_mean"][0]),
                user_ids=data["user_ids"].astype(np.int64),
                item_ids=data["item_ids"].astype(np.int64),
                user_bias=data["user_bias"].astype(np.float64),
                item_bias=data["item_bias"].astype(np.float64),
                user_factors=data["user_factors"].astype(np.float64),
                item_factors=data["item_factors"].astype(np.float64),
                reg=float(meta["reg"]),
                bias_reg_user=float(meta["bias_reg_user"]),
                history=list(meta.get("history", [])),
            )


def train_mf(
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
    ratings: np.ndarray,
    cfg: CFConfig,
    *,
    iterations: int | None = None,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    log=None,
) -> tuple[MFModel, int]:
    """Train the model; returns (model, best_iteration).

    With ``validation`` and ``cfg.early_stopping`` the best iteration on the
    validation RMSE is tracked and the returned model is the best snapshot.
    """
    user_ids = np.asarray(user_ids, dtype=np.int64)
    movie_ids = np.asarray(movie_ids, dtype=np.int64)
    ratings = np.asarray(ratings, dtype=np.float64)

    uniq_users, u_idx = np.unique(user_ids, return_inverse=True)
    uniq_items, i_idx = np.unique(movie_ids, return_inverse=True)
    n_users, n_items, k = len(uniq_users), len(uniq_items), cfg.factors
    mu = float(ratings.mean())

    rng = np.random.default_rng(cfg.seed)
    P = rng.normal(0.0, cfg.init_std, (n_users, k))
    Q = rng.normal(0.0, cfg.init_std, (n_items, k))
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)

    u_order, u_ptr = _group(u_idx, n_users)
    i_order, i_ptr = _group(i_idx, n_items)
    u_items, u_vals = i_idx[u_order], ratings[u_order]
    i_users, i_vals = u_idx[i_order], ratings[i_order]

    val = None
    if validation is not None:
        user_pos = {int(u): j for j, u in enumerate(uniq_users)}
        item_pos = {int(m): j for j, m in enumerate(uniq_items)}
        vu = np.array([user_pos.get(int(u), -1) for u in validation[0]])
        vi = np.array([item_pos.get(int(m), -1) for m in validation[1]])
        keep = (vu >= 0) & (vi >= 0)
        val = (vu[keep], vi[keep], np.asarray(validation[2], dtype=np.float64)[keep])

    total_iterations = iterations or cfg.iterations
    history: list[dict] = []
    best = (float("inf"), 0, None)
    worse_streak = 0
    for it in range(1, total_iterations + 1):
        _solve_side(u_ptr, u_items, u_vals, Q, bi, mu, cfg.reg, cfg.bias_reg_user, bu, P)
        _solve_side(i_ptr, i_users, i_vals, P, bu, mu, cfg.reg, cfg.bias_reg_item, bi, Q)
        entry = {"iteration": it, "train_rmse": _rmse(mu, bu, bi, P, Q, u_idx, i_idx, ratings)}
        if val is not None:
            entry["validation_rmse"] = _rmse(mu, bu, bi, P, Q, *val)
        history.append(entry)
        if log:
            log(f"  ALS iteration {it}: " + ", ".join(
                f"{key}={value:.4f}" for key, value in entry.items() if key != "iteration"))
        if val is not None and cfg.early_stopping:
            score = entry["validation_rmse"]
            if score < best[0] - 1e-5:
                best = (score, it, (bu.copy(), bi.copy(), P.copy(), Q.copy()))
                worse_streak = 0
            else:
                worse_streak += 1
                if worse_streak >= 2:
                    break

    best_iteration = len(history)
    if best[2] is not None:
        best_iteration = best[1]
        bu, bi, P, Q = best[2]

    model = MFModel(
        global_mean=mu,
        user_ids=uniq_users,
        item_ids=uniq_items,
        user_bias=bu,
        item_bias=bi,
        user_factors=P,
        item_factors=Q,
        reg=cfg.reg,
        bias_reg_user=cfg.bias_reg_user,
        history=history,
    )
    return model, best_iteration


def rmse(model: MFModel, user_ids, movie_ids, ratings) -> float:
    """RMSE on arbitrary pairs; unknown users/items fall back to biases."""
    preds = []
    for user_id, movie_id in zip(user_ids, movie_ids):
        u = model.user_index.get(int(user_id))
        i = model.item_index.get(int(movie_id))
        value = model.global_mean
        if u is not None:
            value += model.user_bias[u]
        if i is not None:
            value += model.item_bias[i]
        if u is not None and i is not None:
            value += float(model.user_factors[u] @ model.item_factors[i])
        preds.append(min(5.0, max(0.5, value)))
    preds = np.asarray(preds)
    return float(np.sqrt(np.mean((preds - np.asarray(ratings, dtype=np.float64)) ** 2)))
