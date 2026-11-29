"""Evaluation metrics (section 8.3)."""

from __future__ import annotations

import math
import random

import numpy as np


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def hit_rate(recommended: list[int], relevant: set[int], k: int) -> float:
    return 1.0 if set(recommended[:k]) & relevant else 0.0


def intra_list_diversity(genre_rows: np.ndarray) -> float:
    """1 - mean pairwise genre Jaccard similarity of a recommendation list."""
    n = genre_rows.shape[0]
    if n < 2:
        return 0.0
    g = genre_rows.astype(np.float64)
    inter = g @ g.T
    size = g.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    upper = jac[np.triu_indices(n, k=1)]
    return float(1.0 - upper.mean())


def mean_novelty(novelty_values: np.ndarray) -> float:
    return float(np.mean(novelty_values)) if novelty_values.size else 0.0


def catalog_coverage(lists: list[list[int]], catalog_size: int) -> float:
    items = {m for lst in lists for m in lst}
    return len(items) / catalog_size if catalog_size else 0.0


def personalization(lists: list[list[int]], pairs: int = 3000, seed: int = 42) -> float:
    """1 - mean Jaccard overlap between the lists of random user pairs."""
    if len(lists) < 2:
        return 0.0
    rng = random.Random(seed)
    total, count = 0.0, 0
    for _ in range(pairs):
        a, b = rng.sample(range(len(lists)), 2)
        sa, sb = set(lists[a]), set(lists[b])
        if sa | sb:
            total += len(sa & sb) / len(sa | sb)
            count += 1
    return 1.0 - total / count if count else 0.0
