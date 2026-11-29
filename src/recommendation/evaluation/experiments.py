"""Parameter study: experimental evidence for every parameter of the recommender.

Everything is measured on the VALIDATION protocol of ``tuning.py`` (TEST stays
untouched until the final confirmation):

* one-at-a-time sweeps around the current configuration, paired on the same
  users, for every parameter that the offline data can exercise;
* simulations for parameters the data cannot exercise directly (implicit
  signals by hiding ratings, onboarding, fold-in threshold, background refresh,
  simulated new movies);
* data analyses for distribution-based thresholds (session gaps, genre
  Jaccard, profile scores, quality shrinkage);
* MF hyper-parameters on VALIDATION RMSE.

Selection rule (``decide``): maximise NDCG@10 (M4) among the values that keep
the design constraints (exploration share >= 20% of the list, Novelty and
Catalog coverage at least 95% of the current configuration); move away from
the current value only when the paired 95% CI of the NDCG gain excludes 0.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

from src.recommendation.config import RecommenderConfig, Variant
from src.recommendation.data.loaders import EVENT_CODES
from src.recommendation.evaluation import metrics as M
from src.recommendation.evaluation.protocol import (
    RATING,
    EvalResult,
    EvalWorld,
    UserCase,
    case_profile,
    case_targets,
    evaluate,
    mean_ci,
    paired_difference,
)
from src.recommendation.evaluation.tuning import (
    NEW_USERS_SEGMENT,
    TuningResources,
    catalog_with_quality,
    neighbours_from_edges,
    squared_errors,
    train_world_model,
    world_with_model,
)
from src.recommendation.features import bayesian_average, content_similarities
from src.recommendation.profiles import DISINTERESTED, INTERESTED, UNKNOWN

PRIMARY = "ndcg_at_10"
MIN_EXPLORATION_SHARE = 0.2
NON_INFERIORITY = 0.05
GUARDED = ("novelty", "catalog_coverage")
PAIRED_METRICS = ("ndcg_at_10", "recall_at_10", "hit_rate_at_10", "novelty", "intra_list_diversity",
                  "exploration_share", "candidate_recall", "new_item_share", "new_item_hits")
CONTEXT_SIZE = 5
RMSE_PRACTICAL = 0.001          # RMSE differences below this are treated as ties
VIEW = EVENT_CODES["VIEW"]
LIKE = EVENT_CODES["LIKE"]
DISLIKE = EVENT_CODES["DISLIKE"]


# =============================================================================
# Sweep registry
# =============================================================================
@dataclass
class Sweep:
    key: str                       # config key ("ranking.rho") or composite id
    values: list                   # scalars (applied to key) or dicts of overrides
    stage: str                     # ranking | session | generation | quality | similarity
    group: str                     # display group
    title: str                     # what is varied (Vietnamese)
    population: str = "known"      # known | cold | items
    labels: list[str] | None = None
    transform: str | None = None   # case transformation (simulations)
    min_value: float | None = None # design requirement: smaller values are infeasible
    params: list[str] = field(default_factory=list)   # config keys justified by this sweep
    split_sessions: bool = False   # restart the session on context gaps > timeout (as online)
    grid: dict | None = None       # 2-D sweep layout: {"rows": [key, values], "cols": [key, values]}
    decides: bool = True           # False: evidence only (e.g. the interaction grid), never changes a value

    def overrides(self, value) -> dict:
        return dict(value) if isinstance(value, dict) else {self.key: value}

    def label(self, i: int) -> str:
        if self.labels:
            return self.labels[i]
        return fmt(self.values[i])


def fmt(value, digits: int = 4) -> str:
    """Vietnamese number formatting (decimal comma).

    A non-zero value that would round to 0 keeps its first significant digit
    (0.00003 -> "0,00003", never "+0" or "-0").
    """
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, int):
        return f"{value:,}".replace(",", ".")
    if isinstance(value, float):
        if math.isinf(value) or value >= 1e5:
            return "∞"
        if value == 0:
            return "0"
        while digits < 8 and round(value, digits) == 0:
            digits += 1
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
        return text.replace(".", ",")
    return str(value)


def ratio(a, b, c) -> dict:
    return {"pools.unexplored_ratio": a, "pools.adjacent_ratio": b, "pools.distant_ratio": c}


def weights(a, b, c) -> dict:
    return {"pools.weight_quality": a, "pools.weight_topic": b, "pools.weight_novelty": c}


def symmetric(v) -> dict:
    return {"signals.like_signal": v, "signals.dislike_signal": -v}


def sweep_registry() -> list[Sweep]:
    R, S, G, Q, SIM = "ranking", "session", "generation", "quality", "similarity"
    ratios = [(0.4, 0.4, 0.2), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.34, 0.33, 0.33), (0.5, 0.5, 0.0),
              (0.2, 0.4, 0.4), (1.0, 0.0, 0.0)]
    mixes = [(0.5, 0.3, 0.2), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.34, 0.33, 0.33),
             (0.6, 0.2, 0.2), (0.4, 0.4, 0.2), (0.3, 0.5, 0.2), (0.4, 0.2, 0.4)]
    return [
        # --- final ranking
        Sweep("ranking.rho", [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0], R, "Xếp hạng",
              "ρ — tốc độ chuyển trọng số từ sở thích dài hạn sang phiên"),
        Sweep("ranking.alpha_floor", [0.0, 0.1, 0.2, 0.3, 0.5, 0.7], R, "Xếp hạng",
              "α_min — trọng số tối thiểu của sở thích dài hạn"),
        Sweep("ranking.gamma", [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5], R, "Xếp hạng",
              "γ — trọng số điểm khám phá S_E"),
        Sweep("ranking.exploration_slots", [0, 1, 2, 3, 4], R, "Xếp hạng",
              "Số suất khám phá bảo đảm trong Top-10", min_value=2),
        Sweep("ranking.epsilon", [1e-9, 1e-6, 1e-3], R, "Xếp hạng", "ε — hằng số ổn định số học của S_S",
              labels=["10⁻⁹", "10⁻⁶", "10⁻³"]),
        Sweep("ranking.rho_x_alpha_floor", [{"ranking.rho": r, "ranking.alpha_floor": a}
                                             for a in (0.1, 0.2, 0.3, 0.5) for r in (0.1, 0.2, 0.5, 1.0)],
              R, "Xếp hạng", "Tương tác giữa ρ và α_min (lưới 4 × 4)",
              labels=[f"ρ={fmt(r)}, α_min={fmt(a)}" for a in (0.1, 0.2, 0.3, 0.5) for r in (0.1, 0.2, 0.5, 1.0)],
              params=["ranking.rho", "ranking.alpha_floor"],
              grid={"rows": ["ranking.alpha_floor", [0.1, 0.2, 0.3, 0.5]], "cols": ["ranking.rho", [0.1, 0.2, 0.5, 1.0]]},
              decides=False),
        Sweep("session.timeout_minutes", [15.0, 30.0, 60.0, 120.0, 240.0, 1e6], S, "Phiên",
              "Thời gian chờ hết phiên (phút) — ngữ cảnh được tách phiên như Online", split_sessions=True),
        Sweep("session.decay_half_life_minutes", [5.0, 15.0, 30.0, 60.0, 120.0, 1e6], R, "Phiên",
              "Chu kỳ bán rã của điểm phiên S_S (phút)"),
        # --- session state and in-session refresh
        Sweep("session.ema_beta", [0.3, 0.5, 0.6, 0.7, 0.8, 0.9], S, "Phiên", "β — hệ số EMA của trạng thái phiên"),
        Sweep("session.refresh_min_positive", [1, 2, 3, 4, 6], S, "Phiên",
              "Số tín hiệu tích cực tối thiểu để cập nhật pool phiên"),
        Sweep("session.refresh_min_change", [0.05, 0.15, 0.25, 0.35, 0.5], S, "Phiên",
              "Mức thay đổi trạng thái tối thiểu max|S_t − S_ref|"),
        Sweep("session.max_replacements", [5, 10, 20, 30, 50, 80], S, "Phiên", "Số phim thay tối đa mỗi lần cập nhật"),
        Sweep("session.hot_genres", [1, 2, 3, 4, 6], S, "Phiên", "Số thể loại “nóng” dùng để tìm phim thay thế"),
        Sweep("session.protected_group_floor", [0.0, 0.25, 0.5, 0.75, 1.0], S, "Phiên",
              "Sàn giữ nhóm Unexplored/Distant khi cập nhật"),
        Sweep("signals.positive_threshold", [3.0, 3.5, 4.5], S, "Tín hiệu", "Ngưỡng tín hiệu phiên tích cực E = +1",
              labels=["r ≥ 3", "r ≥ 3,5 (4–5★)", "r ≥ 4,5 (5★)"]),
        Sweep("signals.negative_threshold", [1.5, 2.5, 3.0], S, "Tín hiệu", "Ngưỡng tín hiệu phiên tiêu cực E = −1",
              labels=["r ≤ 1,5 (1★)", "r ≤ 2,5 (1–2★)", "r ≤ 3"]),
        Sweep("signals.view_session", [0.0, 0.25, 0.5, 0.75, 1.0], S, "Tín hiệu",
              "Tín hiệu phiên của VIEW (mô phỏng: ẩn điểm của sự kiện ngữ cảnh)", transform="mask_context_view"),
        # --- candidate generation
        Sweep("session.eta_long_term", [0.0, 0.1, 0.3, 0.5, 0.7, 1.0], G, "Phiên",
              "η — tỷ trọng dài hạn trong TopicScore"),
        Sweep("pools.preference_size", [200, 400, 600, 800, 1000, 1500], G, "Pool", "Kích thước Preference Pool"),
        Sweep("pools.exploration_size", [50, 100, 200, 300, 400, 600, 800], G, "Pool", "Kích thước Exploration Pool"),
        Sweep("pools.group_ratios", [ratio(*r) for r in ratios], G, "Pool",
              "Tỷ lệ nhóm Unexplored / Adjacent / Distant",
              labels=[f"{round(a * 100)}/{round(b * 100)}/{round(c * 100)}" for a, b, c in ratios],
              params=["pools.unexplored_ratio", "pools.adjacent_ratio", "pools.distant_ratio"]),
        Sweep("pools.exploration_weights", [weights(*w) for w in mixes], G, "Pool",
              "Trọng số a / b / c của Score_E (chất lượng / chủ đề / mới lạ)",
              labels=[" / ".join(fmt(x, 2) for x in w) for w in mixes],
              params=["pools.weight_quality", "pools.weight_topic", "pools.weight_novelty"]),
        Sweep("pools.adjacent_threshold", [0.04, 0.06, 0.08, 0.1, 0.12, 0.15], G, "Pool",
              "Ngưỡng Jaccard của nhóm Adjacent"),
        Sweep("pools.distant_threshold", [0.01, 0.02, 0.03, 0.04, 0.06], G, "Pool", "Ngưỡng Jaccard của nhóm Distant"),
        Sweep("pools.fallback_unexplored_genres", [1, 2, 3, 5, 8], G, "Pool",
              "Số thể loại Unexplored dự phòng khi người dùng đã biết mọi thể loại"),
        Sweep("cf.min_item_ratings", [0, 5, 10, 20, 50], G, "Collaborative Filtering",
              "Số rating tối thiểu của phim trong Preference Pool"),
        Sweep("profile.smoothing_k", [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0], G, "Hồ sơ", "k — độ mạnh Bayesian smoothing"),
        Sweep("profile.min_known_interactions", [1, 2, 3, 5, 10], G, "Hồ sơ",
              "Số tương tác tối thiểu để thể loại không còn UNKNOWN"),
        Sweep("profile.interested_threshold", [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], G, "Hồ sơ", "Ngưỡng INTERESTED"),
        Sweep("profile.disinterested_threshold", [-0.2, -0.1, 0.0, 0.05, 0.1, 0.15, 0.2], G, "Hồ sơ",
              "Ngưỡng DISINTERESTED"),
        Sweep("signals.view_long_term", [0.0, 0.1, 0.25, 0.4, 0.6, 1.0], G, "Tín hiệu",
              "Tín hiệu dài hạn của VIEW (mô phỏng: 30% rating lịch sử thành VIEW)", transform="mask_history_view"),
        Sweep("signals.like_dislike", [symmetric(v) for v in (0.5, 0.7, 0.85, 1.0)], G, "Tín hiệu",
              "Tín hiệu dài hạn của LIKE / DISLIKE (mô phỏng: 30% rating lịch sử thành LIKE/DISLIKE)",
              labels=["±0,5", "±0,7", "±0,85", "±1"], transform="mask_history_like",
              params=["signals.like_signal", "signals.dislike_signal"]),
        # --- catalog quality (Q(i) and the quality gate are recomputed)
        Sweep("quality.bayes_m", [0.0, 10.0, 25.0, 50.0, 100.0, 200.0], Q, "Chất lượng", "m — độ co của Q(i)"),
        Sweep("quality.min_ratings_eligible", [5, 10, 20, 50, 100], Q, "Chất lượng",
              "Số rating tối thiểu của cổng chất lượng"),
        Sweep("quality.min_quality_eligible", [3.0, 3.25, 3.5, 3.75, 4.0], Q, "Chất lượng", "Q tối thiểu của cổng chất lượng"),
        # --- neighbours (recomputed from the dense ITEM_CF matrices)
        Sweep("similarity.shrinkage", [0.0, 10.0, 25.0, 50.0, 100.0, 200.0], SIM, "Tương đồng",
              "Hệ số shrinkage của ITEM_CF"),
        Sweep("similarity.min_common", [1, 3, 5, 10, 20], SIM, "Tương đồng", "Số người dùng chung tối thiểu của ITEM_CF"),
        Sweep("similarity.top_k", [10, 20, 50, 100], SIM, "Tương đồng", "Số láng giềng giữ lại cho mỗi phim"),
        # --- simulated new users
        Sweep("pools.cold_start_quality_weight", [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], G, "Người dùng mới",
              "Trọng số chất lượng trong pool người dùng mới", population="cold"),
        Sweep("profile.onboarding_pseudo_count", [0, 1, 2, 3, 5, 10], G, "Người dùng mới",
              "Số quan sát giả cho mỗi thể loại onboarding", population="cold", transform="onboarding"),
        Sweep("pools.onboarding_boost", [0.0, 0.1, 0.3, 0.5, 1.0], G, "Người dùng mới",
              "Điểm cộng khi chọn pool cho thể loại onboarding", population="cold", transform="onboarding"),
        Sweep("pools.onboarding_rating_boost", [0.0, 0.25, 0.5, 1.0], G, "Người dùng mới",
              "Điểm cộng vào cf_score (S_P) cho thể loại onboarding", population="cold", transform="onboarding"),
        # --- simulated new movies
        Sweep("ranking.new_movie_slots", [0, 1, 2, 3], R, "Phim mới", "Số suất bảo đảm cho phim mới",
              population="items", min_value=1),
        Sweep("ranking.new_movie_candidates", [2, 5, 10, 20, 50], R, "Phim mới", "Số phim mới đưa vào tập ứng viên",
              population="items"),
        Sweep("similarity.content_weight", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0], R, "Phim mới",
              "Trọng số cạnh CONTENT trong S_S", population="items"),
        Sweep("similarity.content_year_scale", [1.0, 2.0, 5.0, 10.0, 20.0, 50.0], SIM, "Phim mới",
              "Thang năm của tương đồng CONTENT", population="items"),
    ]


def default_index(sweep: Sweep, cfg: RecommenderConfig) -> int:
    flat = {f"{s}.{k}": v for s, d in cfg.to_dict().items() for k, v in d.items()}
    for i, value in enumerate(sweep.values):
        if all(math.isclose(float(flat[k]), float(v), rel_tol=1e-9, abs_tol=1e-12)
               for k, v in sweep.overrides(value).items()):
            return i
    raise ValueError(f"Sweep {sweep.key} does not contain the current value")


# =============================================================================
# Case transformations (simulations)
# =============================================================================
def onboarding_from_context(case: UserCase, catalog, context_size: int = CONTEXT_SIZE) -> np.ndarray:
    """Simulated sign-up genres: the most frequent genres among well-rated context movies."""
    c, _ = case_targets(case, context_size)
    pos = catalog.positions(case.s_movies[:c])
    liked = pos[(pos >= 0) & (case.s_ratings[:c] >= 4)]
    if liked.size == 0:
        liked = pos[pos >= 0]
    counts = catalog.movie_genres[liked].sum(axis=0).astype(np.float64)
    if counts.max(initial=0) <= 0:
        return np.zeros(catalog.n_genres, dtype=bool)
    order = np.lexsort((-catalog.genre_rating_count, -counts))
    chosen = [g for g in order[:3] if counts[g] > 0]
    mask = np.zeros(catalog.n_genres, dtype=bool)
    mask[chosen] = True
    return mask


def transform_case(case: UserCase, name: str, world: EvalWorld, rng: np.random.Generator) -> UserCase:
    if name == "mask_context_view":
        c, _ = case_targets(case, CONTEXT_SIZE)
        events = np.full(len(case.s_movies), RATING, dtype=np.int8)
        events[:c] = VIEW
        return replace(case, s_events=events)
    if name in ("mask_history_view", "mask_history_like"):
        events = case.h_events.copy()
        hide = (events == RATING) & (rng.random(events.size) < 0.3)
        if name == "mask_history_view":
            events[hide] = VIEW
        else:
            events[hide & (case.h_ratings >= 4)] = LIKE
            events[hide & (case.h_ratings <= 2)] = DISLIKE
        keep = events == RATING
        vector = world.model.fold_in(case.h_movies[keep], case.h_ratings[keep])
        return replace(case, h_events=events, vector=vector)
    if name == "onboarding":
        return replace(case, onboarding=onboarding_from_context(case, world.catalog))
    raise ValueError(f"Unknown transform {name}")


def transformed_world(world: EvalWorld, name: str | None, case_ids: list[int], seed: int = 42) -> EvalWorld:
    if not name:
        return world
    rng = np.random.default_rng(seed)
    cases = list(world.cases)
    for idx in case_ids:
        cases[idx] = transform_case(cases[idx], name, world, rng)
    return replace(world, cases=cases)


# =============================================================================
# Worker side
# =============================================================================
_W: dict = {}


def _init_worker(cache_dir: str) -> None:
    _W.clear()
    _W["dir"] = Path(cache_dir)


def _load(name: str):
    if name not in _W:
        with open(_W["dir"] / f"{name}.pkl", "rb") as fh:
            _W[name] = pickle.load(fh)
    return _W[name]


def compact(result: EvalResult, variants: list[str], catalog_size: int) -> dict:
    """Per-case arrays of the paired metrics + set-level metrics (coverage, personalization)."""
    out = {"case_index": np.asarray(result.case_index, dtype=np.int32), "variants": {}}
    for variant in variants:
        values = {m: np.asarray(result.values[variant][m], dtype=np.float32) for m in PAIRED_METRICS}
        lists = result.lists[variant]
        out["variants"][variant] = {
            "values": values,
            "catalog_coverage": M.catalog_coverage(lists, catalog_size),
            "personalization": M.personalization(lists),
            "latency_ms": float(np.mean(result.latency_ms[variant])) if result.latency_ms[variant] else 0.0,
        }
    out["session_segments"] = list(result.session_segments)
    out["refreshes"] = np.asarray(result.refreshes, dtype=np.int16)
    return out


def _evaluate_task(task: dict) -> dict:
    world: EvalWorld = _load(task["world"])
    base = _load(task.get("config", "config"))
    cfg = base.with_overrides(task.get("overrides", {}))
    case_ids = task["case_ids"]
    if task.get("neighbours"):
        world = replace(world, neighbours=_load(task["neighbours"]))
    if task.get("stage") == "quality":
        world = replace(world, catalog=catalog_with_quality(world.catalog, cfg.quality))
    if task.get("model"):
        world = world_with_model(world, _load(task["model"]))
    world = transformed_world(world, task.get("transform"), case_ids)
    cache = None
    if task.get("cacheable"):
        key = (task["world"], task.get("transform") or "")
        if _W.get("cache_key") != key:
            _W["cache_key"], _W["cache"] = key, {}
        cache = _W["cache"]
    variants = tuple(Variant(v) for v in task.get("variants", ["M4"]))
    result = evaluate(world, cfg, variants=variants, case_ids=case_ids, context_size=CONTEXT_SIZE,
                      generation_cache=cache, split_sessions=bool(task.get("split_sessions")))
    return compact(result, [v.value for v in variants], world.catalog.n_movies)


def _mf_task(task: dict) -> dict:
    resources: TuningResources = _load("resources")
    base = _load("config")
    cf = replace(base.cf, **task["cf"])
    t0 = time.perf_counter()
    model, best_iteration = train_world_model(resources, cf)
    seconds = time.perf_counter() - t0
    errors = squared_errors(model, resources.validation).astype(np.float32)
    out = {"history": model.history, "best_iteration": int(best_iteration), "seconds": round(seconds, 1),
           "errors": errors}
    if task.get("evaluate"):
        world = world_with_model(_load("world_main"), model)
        cfg = base.with_overrides({f"cf.{k}": v for k, v in task["cf"].items()})
        result = evaluate(world, cfg, variants=(Variant.M4,), case_ids=task["case_ids"], context_size=CONTEXT_SIZE)
        out["ranking"] = compact(result, ["M4"], world.catalog.n_movies)
    if task.get("keep_model"):
        out["model"] = model
    return out


def _refit_task() -> dict:
    """Does the final refit on TRAIN + VALIDATION help? Checked once on TEST (no tuning on TEST)."""
    from src.recommendation.collaborative_filtering.mf import train_mf

    world: EvalWorld = _load("world_main")
    resources: TuningResources = _load("resources")
    cfg = _load("config")
    train, val, test = resources.train, resources.validation, resources.test
    t0 = time.perf_counter()
    refit, _ = train_mf(np.concatenate([train.user_id, val.user_id]), np.concatenate([train.movie_id, val.movie_id]),
                        np.concatenate([train.rating, val.rating]), cfg.cf, iterations=resources.best_iteration)
    seconds = time.perf_counter() - t0
    ea = squared_errors(world.model, test)
    eb = squared_errors(refit, test)
    d = eb - ea
    se = float(d.std(ddof=1) / math.sqrt(d.size))
    return {"test_ratings": int(d.size), "iterations": int(resources.best_iteration), "seconds": round(seconds, 1),
            "rmse_train_only": round(float(np.sqrt(ea.mean())), 5), "rmse_refit": round(float(np.sqrt(eb.mean())), 5),
            "mse_diff": {"mean": round(float(d.mean()), 6), "low": round(float(d.mean() - 1.96 * se), 6),
                         "high": round(float(d.mean() + 1.96 * se), 6)}}


def _special_task(task: dict) -> dict:
    """Fold-in threshold and background refresh simulations (two arms per point)."""
    if task["kind"] == "refit":
        return _refit_task()
    world: EvalWorld = _load("world_main")
    resources: TuningResources = _load("resources")
    cfg = _load("config")
    kind, n = task["kind"], int(task["n"])
    model = world.model
    arms: dict[str, list[UserCase]] = {"a": [], "b": []}
    if kind == "foldin":
        seq = resources.sequences
        for user_id in task["users"]:
            rows = resources.new_user_rows[user_id]
            movies, ratings, times = seq.movie_id[rows], seq.rating[rows], seq.timestamp[rows]
            c = min(n, CONTEXT_SIZE)
            start = n - c
            base = dict(user_id=int(user_id), h_movies=movies[:n], h_events=np.full(n, RATING, dtype=np.int8),
                        h_ratings=ratings[:n], s_movies=movies[start:n + 30], s_ratings=ratings[start:n + 30],
                        s_times=times[start:n + 30], segment=NEW_USERS_SEGMENT, context=c, window=30)
            arms["a"].append(UserCase(cold=True, **base))
            arms["b"].append(UserCase(cold=False, vector=model.fold_in(movies[:n], ratings[:n]), **base))
    elif kind == "refresh":
        by_id = {case.user_id: case for case in world.cases if not case.cold}
        for user_id in task["users"]:
            case = by_id[user_id]
            c = min(n, CONTEXT_SIZE)
            new_m, new_r = case.s_movies[:n], case.s_ratings[:n]
            seq = dict(s_movies=case.s_movies[n - c:], s_ratings=case.s_ratings[n - c:], s_times=case.s_times[n - c:],
                       context=c, segment=case.segment)
            stale_vec = model.fold_in(case.h_movies, case.h_ratings)
            # Stale arm: long-term state from before the n new ratings (they are still excluded from lists).
            arms["a"].append(UserCase(user_id=case.user_id, h_movies=case.h_movies, h_events=case.h_events,
                                      h_ratings=case.h_ratings, vector=stale_vec, extra_excluded=new_m, **seq))
            fresh_vec = model.fold_in(np.concatenate([case.h_movies, new_m]), np.concatenate([case.h_ratings, new_r]))
            arms["b"].append(UserCase(user_id=case.user_id, h_movies=np.concatenate([case.h_movies, new_m]),
                                      h_events=np.concatenate([case.h_events, np.full(n, RATING, dtype=np.int8)]),
                                      h_ratings=np.concatenate([case.h_ratings, new_r]), vector=fresh_vec, **seq))
    out = {}
    for arm, cases in arms.items():
        sub = replace(world, cases=cases)
        result = evaluate(sub, cfg, variants=(Variant.M4,), case_ids=list(range(len(cases))), context_size=CONTEXT_SIZE)
        out[arm] = compact(result, ["M4"], world.catalog.n_movies)
    return out


def run_task(task: dict) -> dict:
    started = time.perf_counter()
    try:
        if task["type"] == "eval":
            payload = _evaluate_task(task)
        elif task["type"] == "mf":
            payload = _mf_task(task)
        else:
            payload = _special_task(task)
        return {"id": task["id"], "ok": True, "payload": payload, "seconds": round(time.perf_counter() - started, 1)}
    except Exception as exc:  # reported, never fatal for the study
        return {"id": task["id"], "ok": False, "error": f"{exc.__class__.__name__}: {exc}",
                "trace": traceback.format_exc(limit=6), "seconds": round(time.perf_counter() - started, 1)}


# =============================================================================
# Aggregation helpers
# =============================================================================
def _arrays(payload: dict, variant: str = "M4") -> tuple[np.ndarray, dict]:
    v = payload["variants"][variant]
    return payload["case_index"], v


def point_metrics(payload: dict, variant: str = "M4") -> dict:
    _, v = _arrays(payload, variant)
    out = {}
    for name, values in v["values"].items():
        mean, low, high = mean_ci(values)
        out[name] = {"mean": round(mean, 6), "low": round(low, 6), "high": round(high, 6)}
    out["catalog_coverage"] = {"mean": round(v["catalog_coverage"], 6)}
    out["personalization"] = {"mean": round(v["personalization"], 6)}
    out["latency_ms"] = {"mean": round(v["latency_ms"], 3)}
    out["users"] = int(len(payload["case_index"]))
    return out


def paired(payload_a: dict, payload_b: dict, metric: str = PRIMARY, variant: str = "M4") -> dict:
    """b - a on common cases (mean, 95% CI, significance)."""
    ia, va = _arrays(payload_a, variant)
    ib, vb = _arrays(payload_b, variant)
    ra = EvalResult(case_index=list(ia))
    ra.values = {variant: {metric: va["values"][metric]}}
    rb = EvalResult(case_index=list(ib))
    rb.values = {variant: {metric: vb["values"][metric]}}
    d = paired_difference(ra, rb, variant, metric)
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}


def feasibility(sweep: Sweep, value, metrics: dict, reference: dict) -> tuple[bool, str]:
    if sweep.min_value is not None and not isinstance(value, dict) and float(value) < sweep.min_value:
        return False, "Vi phạm yêu cầu thiết kế"
    if metrics["exploration_share"]["mean"] < MIN_EXPLORATION_SHARE - 1e-6:
        return False, "Tỷ lệ khám phá < 20%"
    for name in GUARDED:
        if metrics[name]["mean"] < (1 - NON_INFERIORITY) * reference[name]["mean"] - 1e-12:
            return False, f"{'Novelty' if name == 'novelty' else 'Coverage'} giảm > 5%"
    return True, ""


def adjusted(diff: dict, comparisons: int, alpha: float = 0.05) -> dict:
    """Bonferroni-adjusted interval of a paired difference (``comparisons`` values vs the current one).

    The best of several values is compared with the current value; a per-sweep
    Bonferroni correction (a conservative form of Dunnett's many-to-one test) keeps
    the chance of a spurious change at <= alpha for each parameter.
    """
    m = max(int(comparisons), 1)
    z = NormalDist().inv_cdf(1 - alpha / (2 * m))
    se = (diff["high"] - diff["low"]) / (2 * 1.959964)
    low, high = diff["mean"] - z * se, diff["mean"] + z * se
    return {"mean": diff["mean"], "low": round(low, 6), "high": round(high, 6), "z": round(z, 3), "comparisons": m,
            "significant": bool(low > 0 or high < 0)}


def decide(sweep: Sweep, points: list[dict], d_index: int) -> dict:
    """Best feasible value by NDCG@10; change only on a significant (Bonferroni-adjusted) paired gain."""
    current = points[d_index]
    m = len(points) - 1
    for p in points:
        p["diff_adjusted"] = adjusted(p["diff"], m)
    feasible = [p for p in points if p["feasible"]]

    def closeness(p):
        # Exact ties (e.g. a floor that never binds offline) go to the current value,
        # then to the value closest to it: the data cannot tell them apart.
        if p is current:
            return 0.0
        if p.get("value") is not None and current.get("value") is not None:
            return -abs(float(p["value"]) - float(current["value"]))
        return -1e9

    best = (max(feasible, key=lambda p: (round(p["metrics"][PRIMARY]["mean"], 9), closeness(p)))
            if feasible else current)
    gain = best["diff_adjusted"]
    rel = gain["mean"] / max(current["metrics"][PRIMARY]["mean"], 1e-12)
    ci = f"KTC {fmt(100 * (1 - 0.05 / max(m, 1)), 2)}% đã hiệu chỉnh cho {m} so sánh: {fmt(gain['low'], 4)} … {fmt(gain['high'], 4)}"
    if best is current:
        verdict, text = "KEEP", (f"Giá trị hiện tại {current['label']} cho NDCG@10 cao nhất trong các giá trị "
                                 f"thỏa ràng buộc.")
    elif not gain["significant"] or gain["mean"] <= 0:
        verdict, text = "KEEP", (f"NDCG@10 cao nhất tại {best['label']} ({'+' if gain['mean'] > 0 else ''}"
                                 f"{fmt(gain['mean'], 4)}) nhưng không có ý nghĩa thống kê ({ci}), giữ {current['label']}.")
    else:
        verdict, text = "CHANGE", (f"Đổi {current['label']} → {best['label']}: NDCG@10 {'+' if gain['mean'] > 0 else ''}"
                                   f"{fmt(gain['mean'], 4)} ({'+' if rel > 0 else ''}{fmt(rel * 100, 1)}%; {ci}), "
                                   f"thỏa ràng buộc khám phá.")
    infeasible = [p["label"] for p in points if not p["feasible"]]
    if infeasible:
        text += " Loại vì vi phạm ràng buộc: " + ", ".join(infeasible) + "."
    return {"verdict": verdict, "selected_index": points.index(best) if verdict == "CHANGE" else d_index,
            "selected_label": best["label"] if verdict == "CHANGE" else current["label"], "text": text,
            "comparisons": m}


# =============================================================================
# Data analyses (main process)
# =============================================================================
def log_density_valley(gaps_seconds: np.ndarray, lo_minutes: float = 5, hi_minutes: float = 1440,
                       step: float = 0.1, smooth: int = 2) -> dict:
    """Valley of the inter-activity time density on a log10 scale.

    Inter-activity times are bimodal on a log scale (within-session vs between-session
    gaps, Halfaker et al. 2015); a session cutoff belongs in the valley between the modes.
    """
    x = np.log10(gaps_seconds[gaps_seconds > 0].astype(np.float64))
    edges = np.arange(0.0, x.max() + step, step)
    counts = np.histogram(x, bins=edges)[0].astype(np.float64)
    density = counts / (x.size * step)
    kernel = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    smoothed = np.convolve(density, kernel, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2
    window = (centres >= math.log10(lo_minutes * 60)) & (centres <= math.log10(hi_minutes * 60))
    i = int(np.flatnonzero(window)[np.argmin(smoothed[window])])
    return {"valley_minutes": round(float(10 ** centres[i]) / 60, 1),
            "valley_density": round(float(smoothed[i]), 5),
            "curve": [{"log10_seconds": round(float(c), 2), "density": round(float(d), 5)}
                      for c, d in zip(centres, smoothed)]}


def analyze_session_gaps(train) -> dict:
    order = np.lexsort((train.interaction_id, train.timestamp, train.user_id))
    users, times = train.user_id[order], train.timestamp[order].astype(np.int64)
    same = users[1:] == users[:-1]
    gaps = (times[1:] - times[:-1])[same]
    edges_min = [0, 1, 5, 15, 30, 60, 120, 360, 1440, 10080, float("inf")]
    labels = ["< 1 phút", "1–5 phút", "5–15 phút", "15–30 phút", "30–60 phút", "1–2 giờ", "2–6 giờ",
              "6–24 giờ", "1–7 ngày", "> 7 ngày"]
    gm = gaps / 60.0
    histogram = [{"label": lab, "count": int(((gm >= lo) & (gm < hi)).sum())}
                 for lab, lo, hi in zip(labels, edges_min[:-1], edges_min[1:])]
    timeouts = [5, 10, 15, 30, 45, 60, 90, 120, 240, 480, 1440]
    n_users = int(np.unique(users).size)
    rows = []
    for t in timeouts:
        breaks = int((gaps > t * 60).sum())
        sessions = n_users + breaks
        rows.append({"timeout_minutes": t, "sessions": sessions, "events_per_session": round(len(users) / sessions, 2),
                     "share_gaps_split": round(breaks / max(gaps.size, 1), 5)})
    for i, row in enumerate(rows):
        prev = rows[i - 1]["sessions"] if i else None
        row["change_vs_previous"] = None if prev is None else round(row["sessions"] / prev - 1, 4)
    pct = {f"p{q}": round(float(np.percentile(gm, q)), 2) for q in (50, 75, 90, 95, 99)}
    return {"gaps": int(gaps.size), "histogram": histogram, "valley": log_density_valley(gaps),
            "timeouts": rows, "gap_percentiles_minutes": pct,
            "share_over_60_minutes": round(float((gm > 60).mean()), 5)}


def analyze_context_dt(world: EvalWorld, case_ids: list[int]) -> dict:
    dts = []
    for idx in case_ids:
        case = world.cases[idx]
        c, targets = case_targets(case, CONTEXT_SIZE)
        if c == 0 or not targets:
            continue
        t = case.s_times[:c].astype(np.int64)
        dts.extend(((t[-1] - t) / 60.0).tolist())
    dts = np.asarray(dts)
    out = {"events": int(dts.size),
           "percentiles_minutes": {f"p{q}": round(float(np.percentile(dts, q)), 2) for q in (50, 75, 90, 95, 99)},
           "share_over": {f"{m}": round(float((dts > m).mean()), 4) for m in (1, 5, 15, 30, 60)}}
    out["mean_decay"] = {f"{h}": round(float(np.mean(np.exp(-math.log(2) / h * dts))), 4) for h in (5, 15, 30, 60, 120)}
    return out


def analyze_profiles(world: EvalWorld, cfg: RecommenderConfig, case_ids: list[int]) -> dict:
    values, statuses = [], np.zeros(4, dtype=np.int64)
    known_counts = []
    for idx in case_ids:
        profile = case_profile(world.cases[idx], world.catalog, cfg)
        known = profile.status != UNKNOWN
        values.extend(profile.smoothed[known].tolist())
        statuses += np.bincount(profile.status.astype(np.int64), minlength=4)
        known_counts.append(int(known.sum()))
    v = np.asarray(values)
    bins = np.round(np.arange(-0.6, 1.01, 0.1), 2)
    hist = np.histogram(np.clip(v, -0.6, 1.0), bins=bins)[0]
    users = max(len(case_ids), 1)
    return {"genres_known": int(v.size), "histogram": [{"low": float(lo), "high": float(hi), "count": int(c)}
                                                       for lo, hi, c in zip(bins[:-1], bins[1:], hist)],
            "percentiles": {f"p{q}": round(float(np.percentile(v, q)), 4) for q in (10, 15, 25, 50, 75, 90)},
            "share_below_disinterested": round(float((v < cfg.profile.disinterested_threshold).mean()), 4),
            "share_at_least_interested": round(float((v >= cfg.profile.interested_threshold).mean()), 4),
            "per_user": {"UNKNOWN": round(statuses[0] / users, 2), "DISINTERESTED": round(statuses[1] / users, 2),
                         "WEAK_INTEREST": round(statuses[2] / users, 2), "INTERESTED": round(statuses[3] / users, 2)}}


def analyze_genre_jaccard(world: EvalWorld, cfg: RecommenderConfig, case_ids: list[int]) -> dict:
    catalog = world.catalog
    jac = catalog.genre_jaccard
    iu = np.triu_indices(catalog.n_genres, k=1)
    values = jac[iu]
    pairs = sorted(({"a": catalog.genre_names[a], "b": catalog.genre_names[b], "jaccard": round(float(jac[a, b]), 4)}
                    for a, b in zip(*iu)), key=lambda p: -p["jaccard"])
    adjacent, distant = [], []
    for idx in case_ids:
        profile = case_profile(world.cases[idx], catalog, cfg)
        interested = np.flatnonzero(profile.status == INTERESTED)
        if interested.size == 0:
            continue
        sub = jac[:, interested].copy()
        sub[interested, np.arange(interested.size)] = 0
        adj = sub.max(axis=1)
        open_mask = (profile.status != INTERESTED) & (profile.status != DISINTERESTED)
        adjacent.append(int((open_mask & (adj >= cfg.pools.adjacent_threshold)).sum()))
        distant.append(int((open_mask & (adj < cfg.pools.distant_threshold)).sum()))
    return {"pairs": int(values.size), "top_pairs": pairs[:12],
            "percentiles": {f"p{q}": round(float(np.percentile(values, q)), 4) for q in (25, 50, 75, 90, 95)},
            "share_ge_adjacent": round(float((values >= cfg.pools.adjacent_threshold).mean()), 4),
            "share_lt_distant": round(float((values < cfg.pools.distant_threshold).mean()), 4),
            "sorted_values": [round(float(x), 4) for x in np.sort(values)],
            "per_user_adjacent_genres": round(float(np.mean(adjacent)), 2) if adjacent else 0.0,
            "per_user_distant_genres": round(float(np.mean(distant)), 2) if distant else 0.0}


def analyze_quality(world: EvalWorld, resources: TuningResources, cfg: RecommenderConfig) -> dict:
    catalog = world.catalog
    val = resources.validation
    pos = catalog.positions(val.movie_id)
    ok = pos >= 0
    count, mean, c = catalog.rating_count[pos[ok]].astype(np.float64), catalog.rating_mean[pos[ok]], catalog.global_mean
    target = val.rating[ok]
    predictor = []
    for m in (0, 2, 5, 10, 25, 50, 100, 200, 400):
        q = bayesian_average(count, mean, c, m)
        predictor.append({"m": m, "rmse": round(float(np.sqrt(np.mean((q - target) ** 2))), 5)})
    # Empirical-Bayes prior strength m* = within-movie variance / variance of true movie means.
    train = resources.train
    tpos = catalog.positions(train.movie_id)
    sums = np.bincount(tpos, weights=train.rating, minlength=catalog.n_movies)
    sq = np.bincount(tpos, weights=train.rating ** 2, minlength=catalog.n_movies)
    n = catalog.rating_count.astype(np.float64)
    big = n >= 30
    within = float(np.sum(sq[big] - sums[big] ** 2 / n[big]) / np.sum(n[big] - 1))
    means = sums[big] / n[big]
    between = float(np.var(means) - np.mean(within / n[big]))
    m_star = within / max(between, 1e-9)
    # Reliability of the mean rating as a function of the number of ratings (subsampling).
    rng = np.random.default_rng(42)
    movies = np.flatnonzero(n >= 200)
    by_movie = {int(p): train.rating[tpos == p] for p in movies[:300]}
    stability = []
    for v in (5, 10, 20, 50, 100):
        errs = [abs(rng.choice(r, size=v, replace=False).mean() - r.mean()) for r in by_movie.values()]
        stability.append({"ratings": v, "mean_abs_error": round(float(np.mean(errs)), 4),
                          "p90_abs_error": round(float(np.percentile(errs, 90)), 4)})
    # Eligible movies per genre under several gates (exploration needs candidates in every genre).
    gates = []
    for min_r in (5, 10, 20, 50, 100):
        for min_q in (3.25, 3.5, 3.75):
            qcfg = replace(cfg.quality, min_ratings_eligible=min_r, min_quality_eligible=min_q)
            cat = catalog_with_quality(catalog, qcfg)
            per_genre = catalog.movie_genres[cat.eligible].sum(axis=0)
            gates.append({"min_ratings": min_r, "min_quality": min_q, "eligible": int(cat.eligible.sum()),
                          "min_per_genre": int(per_genre.min()),
                          "thin_genres": [catalog.genre_names[g] for g in np.flatnonzero(per_genre < 10)]})
    current = catalog_with_quality(catalog, cfg.quality)
    per_genre = catalog.movie_genres[current.eligible].sum(axis=0)
    return {"predictor": predictor, "empirical_bayes": {"within_variance": round(within, 4),
                                                        "between_variance": round(between, 4),
                                                        "m_star": round(m_star, 2)},
            "stability": stability, "gates": gates,
            "eligible_per_genre": [{"genre": catalog.genre_names[g], "eligible": int(per_genre[g]),
                                    "movies": int(catalog.movie_genres[:, g].sum())}
                                   for g in np.argsort(per_genre)]}


def analyze_signals(train) -> dict:
    r = train.rating
    counts = {str(int(k)): int((r == k).sum()) for k in (1, 2, 3, 4, 5)}
    f = np.clip((r - 3.0) / 2.0, -1, 1)
    e = np.where(r >= 3.5, 1.0, np.where(r <= 2.5, -1.0, 0.0))
    return {"rating_counts": counts, "mean_rating": round(float(r.mean()), 4),
            "expected_f": round(float(f.mean()), 4), "expected_e": round(float(e.mean()), 4),
            "expected_f_given_positive": round(float(f[r >= 4].mean()), 4),
            "expected_f_given_negative": round(float(f[r <= 2].mean()), 4),
            "share_positive": round(float((r >= 4).mean()), 4), "share_negative": round(float((r <= 2).mean()), 4)}


# =============================================================================
# Study driver
# =============================================================================
def _dump(cache_dir: Path, name: str, obj) -> None:
    with open(cache_dir / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def mf_plan() -> list[dict]:
    plan = []
    for k in (16, 32, 64, 128):
        for reg in (0.05, 0.08, 0.10, 0.13, 0.20):
            plan.append({"series": "grid", "cf": {"factors": k, "reg": reg},
                         "evaluate": (reg == 0.10) or (k == 64)})
    for b in (0.0, 2.0, 5.0, 20.0, 50.0):
        plan.append({"series": "bias_reg_user", "cf": {"bias_reg_user": b}, "evaluate": True})
    for b in (0.0, 5.0, 10.0, 25.0, 50.0):
        plan.append({"series": "bias_reg_item", "cf": {"bias_reg_item": b}, "evaluate": True})
    for s in (0.01, 0.05, 0.3):
        plan.append({"series": "init_std", "cf": {"init_std": s}})
    for seed in (7, 123, 2024):
        plan.append({"series": "seed", "cf": {"seed": seed}})
    plan.append({"series": "iterations", "cf": {"iterations": 40, "early_stopping": False}})
    return plan


def run_parameter_study(
    db,
    *,
    dataset_id: int | None = None,
    sample: int = 2500,
    workers: int = 2,
    only: list[str] | None = None,
    skip_mf: bool = False,
    cache_dir: Path | None = None,
    base_overrides: dict | None = None,
    round_no: int = 1,
    log=print,
) -> dict:
    """One round of the study around ``RecommenderConfig()`` + ``base_overrides``.

    Round 2+ re-sweeps every parameter around the configuration accepted in the
    previous round (coordinate-wise search), so the final values are each tested
    against their neighbours with all other parameters at their final values.
    """
    from src.core.config import ARTIFACT_DIR
    from src.recommendation.evaluation.tuning import build_tuning_world, world_with_neighbours
    from src.recommendation.pipeline.offline import latest_dataset_id

    started = time.perf_counter()
    base_overrides = dict(base_overrides or {})
    original = RecommenderConfig()
    cfg = original.with_overrides(base_overrides)
    dataset_id = dataset_id or latest_dataset_id(db)
    cache_dir = Path(cache_dir or Path(ARTIFACT_DIR) / "experiments" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    sweeps = [s for s in sweep_registry() if not only or s.key in only or s.group in only]

    # ------------------------------------------------------------ main world
    world, resources = build_tuning_world(db, dataset_id, cfg, new_users=1000, with_test=True, log=log)
    known = [i for i, c in enumerate(world.cases) if not c.cold]
    cold = [i for i, c in enumerate(world.cases) if c.cold]
    rng = np.random.default_rng(42)
    sample_ids = sorted(rng.choice(known, size=min(sample, len(known)), replace=False).tolist())
    log(f"Known-user cases: {len(known)} (sample {len(sample_ids)}), simulated new users: {len(cold)}")

    analyses = {
        "session_gaps": analyze_session_gaps(resources.train),
        "context_dt": analyze_context_dt(world, sample_ids),
        "profiles": analyze_profiles(world, cfg, sample_ids),
        "genre_jaccard": analyze_genre_jaccard(world, cfg, sample_ids),
        "quality": analyze_quality(world, resources, cfg),
        "signals": analyze_signals(resources.train),
        "mf_learning_curve": [h for h in resources.mf_history if "train_rmse" in h],
    }
    log("Data analyses done")

    neighbour_files: dict[tuple, str] = {}
    for sweep in sweeps:
        if sweep.stage != "similarity" or sweep.population != "known":
            continue
        for i, value in enumerate(sweep.values):
            scfg = replace(cfg.similarity, **{sweep.key.split(".")[1]: value})
            name = f"nb_{sweep.key.split('.')[1]}_{i}"
            _dump(cache_dir, name, world_with_neighbours(world, resources, scfg).neighbours)
            neighbour_files[(sweep.key, i)] = name
    resources.dense = None
    _dump(cache_dir, "world_main", world)
    _dump(cache_dir, "resources", resources)
    _dump(cache_dir, "config", cfg)
    world_meta = dict(world.meta)
    catalog_size = world.catalog.n_movies
    sample_users = {world.cases[i].user_id for i in sample_ids}
    sequence_lengths = {c.user_id: len(c.s_movies) for c in world.cases if not c.cold}
    del world

    # ------------------------------------------------------- new-movie world
    items_sweeps = [s for s in sweeps if s.population == "items"]
    items_meta = None
    items_ids: list[int] = []
    if items_sweeps:
        iworld, iresources = build_tuning_world(db, dataset_id, cfg, new_users=1000, new_movies=200,
                                                keep_dense=False, log=log)
        items_meta = dict(iworld.meta)
        # Same users as the main sample (case indices differ between worlds).
        items_ids = [i for i, c in enumerate(iworld.cases) if not c.cold and c.user_id in sample_users]
        for sweep in items_sweeps:
            if sweep.stage != "similarity":
                continue
            item_edges = None
            for i, value in enumerate(sweep.values):
                scfg = replace(cfg.similarity, **{sweep.key.split(".")[1]: value})
                if item_edges is None:
                    item_edges = _items_item_edges(iworld)
                content = content_similarities(iworld.catalog.movie_genres, iworld.catalog.release_years,
                                               iworld.catalog.popularity, scfg)
                name = f"nbi_{sweep.key.split('.')[1]}_{i}"
                _dump(cache_dir, name, neighbours_from_edges(iworld.catalog, item_edges, content))
                neighbour_files[(sweep.key, i)] = name
        _dump(cache_dir, "world_items", iworld)
        del iworld, iresources

    # ----------------------------------------------------------------- tasks
    tasks: list[dict] = []
    tid = 0

    def add(**task):
        nonlocal tid
        tid += 1
        task["id"] = tid
        tasks.append(task)
        return tid

    def population_ids(pop: str) -> list[int]:
        return {"cold": cold, "items": items_ids}.get(pop, sample_ids)

    baseline_ids = {
        "known": add(type="eval", world="world_main", case_ids=sample_ids, variants=["M1", "M2", "M3", "M4"],
                     cacheable=True),
        "cold": add(type="eval", world="world_main", case_ids=cold, variants=["M1", "M2", "M3", "M4"]),
    }
    if items_sweeps:
        baseline_ids["items"] = add(type="eval", world="world_items", case_ids=items_ids,
                                    variants=["M1", "M2", "M3", "M4"], cacheable=True)
    sweep_tasks: dict[str, list[int]] = {}
    for sweep in sweeps:
        ids = []
        for i, value in enumerate(sweep.values):
            world_name = "world_items" if sweep.population == "items" else "world_main"
            ids.append(add(type="eval", world=world_name, case_ids=population_ids(sweep.population),
                           overrides=sweep.overrides(value), stage=sweep.stage, transform=sweep.transform,
                           neighbours=neighbour_files.get((sweep.key, i)), split_sessions=sweep.split_sessions,
                           cacheable=sweep.stage in ("ranking", "session", "similarity")
                           and sweep.transform in (None, "mask_context_view")))
        sweep_tasks[sweep.key] = ids

    special: dict[str, dict[int, int]] = {"foldin": {}, "refresh": {}}
    if not only or "background" in only:
        long_users = [u for u, rows in resources.new_user_rows.items() if rows.size >= 50]
        for n in (1, 2, 3, 5, 8, 10, 15, 20):
            special["foldin"][n] = add(type="special", kind="foldin", n=n, users=long_users)
        for n in (5, 10, 20, 40):
            users = [u for u, length in sequence_lengths.items() if length >= n + 5]
            users = sorted(np.random.default_rng(n).choice(users, size=min(1500, len(users)), replace=False).tolist())
            special["refresh"][n] = add(type="special", kind="refresh", n=n, users=users)
    mf_ids = []
    refit_id = None
    if not skip_mf and (not only or "cf" in only):
        refit_id = add(type="special", kind="refit", n=0)
        for entry in mf_plan():
            mf_ids.append((entry, add(type="mf", cf=entry["cf"], evaluate=entry.get("evaluate", False),
                                      case_ids=sample_ids)))

    # Heavy tasks first so the pool stays busy until the end.
    order = sorted(tasks, key=lambda t: (0 if t["type"] == "mf" else 1, -len(t.get("case_ids", []))))
    results: dict[int, dict] = {}
    log(f"Running {len(tasks)} tasks on {workers} worker(s)...")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t_pool = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(cache_dir),)) as pool:
        futures = {pool.submit(run_task, task): task["id"] for task in order}
        for done, future in enumerate(as_completed(futures), start=1):
            res = future.result()
            results[res["id"]] = res
            if not res["ok"]:
                log(f"  task {res['id']} FAILED: {res['error']}")
            if done % 10 == 0 or done == len(tasks):
                log(f"  {done}/{len(tasks)} tasks ({time.perf_counter() - t_pool:.0f}s)")

    def payload(task_id: int) -> dict | None:
        res = results.get(task_id)
        return res["payload"] if res and res["ok"] else None

    # --------------------------------------------------------------- report
    baseline = {}
    for pop, task_id in baseline_ids.items():
        p = payload(task_id)
        if p is not None:
            baseline[pop] = {v: point_metrics(p, v) for v in ("M1", "M2", "M3", "M4")}
    sweep_reports = {}
    for sweep in sweeps:
        payloads = [payload(t) for t in sweep_tasks[sweep.key]]
        if any(p is None for p in payloads):
            sweep_reports[sweep.key] = {"error": "Một số điểm thực nghiệm lỗi", "title": sweep.title}
            continue
        d_index = default_index(sweep, cfg)
        reference = point_metrics(payloads[d_index])
        points = []
        for i, (value, p) in enumerate(zip(sweep.values, payloads)):
            metrics = point_metrics(p)
            ok, why = feasibility(sweep, value, metrics, reference)
            points.append({"label": sweep.label(i), "value": value if not isinstance(value, dict) else None,
                           "overrides": sweep.overrides(value), "is_default": i == d_index, "metrics": metrics,
                           "diff": paired(payloads[d_index], p), "feasible": ok, "infeasible_reason": why})
        decision = decide(sweep, points, d_index)
        sweep_reports[sweep.key] = {
            "key": sweep.key, "group": sweep.group, "title": sweep.title, "population": sweep.population,
            "stage": sweep.stage, "transform": sweep.transform, "params": sweep.params or [sweep.key],
            "split_sessions": sweep.split_sessions, "grid": sweep.grid, "decides": sweep.decides,
            "default_index": d_index, "points": points, "decision": decision,
        }

    special_reports = _special_reports(special, payload, cfg)
    mf_report = _mf_report(mf_ids, payload, resources, cfg) if mf_ids else None
    if mf_report is not None and refit_id is not None:
        mf_report["refit"] = payload(refit_id)

    report = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": int(dataset_id),
        "protocol": {
            "name": "VALIDATION", "world": world_meta, "items_world": items_meta,
            "known_cases": len(known), "sample_cases": len(sample_ids), "cold_cases": len(cold),
            "context_size": CONTEXT_SIZE, "relevance": "rating >= 4", "k": 10, "variant": "M4",
            "primary_metric": PRIMARY, "min_exploration_share": MIN_EXPLORATION_SHARE,
            "non_inferiority": NON_INFERIORITY, "confidence": 0.95, "seed": 42,
            "catalog_size": catalog_size, "tasks": len(tasks),
            "failed_tasks": [r["id"] for r in results.values() if not r["ok"]],
        },
        "baseline": baseline,
        "sweeps": sweep_reports,
        "special": special_reports,
        "mf": mf_report,
        "analyses": analyses,
        "current_config": cfg.to_dict(),
        "original_config": original.to_dict(),
        "base_overrides": base_overrides,
        "round": round_no,
        "duration_seconds": round(time.perf_counter() - started, 1),
    }
    report["recommended_overrides"] = recommended_overrides(report)
    report["cumulative_overrides"] = cumulative(report)
    return report


def cumulative(report: dict) -> dict:
    """Changes relative to the original configuration: base of this round + this round's changes."""
    out = dict(report.get("base_overrides") or {})
    out.update(report.get("recommended_overrides") or {})
    original = RecommenderConfig.from_dict(report.get("original_config") or report["current_config"]).to_dict()
    flat = {f"{s}.{k}": v for s, d in original.items() for k, v in d.items()}
    return {k: v for k, v in out.items() if flat.get(k) != v}


def redecide(report: dict, references: dict | None = None) -> dict:
    """Recompute every decision of a stored report with the current rule (no re-evaluation).

    references: M4 metrics of the *original* configuration per population (known / cold /
    items). The non-inferiority guard is then measured against that fixed reference, so
    small losses cannot accumulate over rounds. Sweeps that change the protocol itself
    (simulated signals, session splitting) keep their own current point as reference.
    """
    registry = {s.key: s for s in sweep_registry()}
    for key, sweep in report["sweeps"].items():
        if "points" not in sweep:
            continue
        spec = registry.get(key) or Sweep(key, [p["overrides"] for p in sweep["points"]], sweep["stage"],
                                          sweep["group"], sweep["title"])
        sweep["decides"] = spec.decides
        own = sweep["points"][sweep["default_index"]]["metrics"]
        fixed = (references or {}).get(sweep.get("population", "known"))
        reference = own if (fixed is None or sweep.get("transform") or sweep.get("split_sessions")) else fixed
        sweep["guard_reference"] = "own" if reference is own else "original"
        for i, point in enumerate(sweep["points"]):
            value = spec.values[i] if i < len(spec.values) else point["overrides"]
            ok, why = feasibility(spec, value, point["metrics"], reference)
            point["feasible"], point["infeasible_reason"] = ok, why
        sweep["decision"] = decide(spec, sweep["points"], sweep["default_index"])
    mf = report.get("mf") or {}
    for name, item in (mf.get("series") or {}).items():
        if name in ("bias_reg_user", "bias_reg_item", "init_std") and item.get("verdict") == "CHANGE":
            guard = item.get("ranking_diff")
            if guard is None:
                item.update(verdict="KEEP", note="RMSE tốt hơn nhưng chưa kiểm tra NDCG@10")
            elif guard["significant"] and guard["mean"] < 0:
                item.update(verdict="KEEP", note="RMSE tốt hơn nhưng NDCG@10 giảm có ý nghĩa thống kê")
    report["recommended_overrides"] = recommended_overrides(report)
    report["cumulative_overrides"] = cumulative(report)
    return report


def _items_item_edges(world: EvalWorld):
    """ITEM_CF edges of a world, reconstructed from its neighbour lists (CONTENT edges dropped)."""
    from src.recommendation.features import SimilarityEdges

    catalog = world.catalog
    src, dst, sim = [], [], []
    for movie_id, (ids, sims, is_content) in world.neighbours.items():
        keep = ~is_content
        s = catalog.movie_index.get(int(movie_id))
        if s is None or not keep.any():
            continue
        t = catalog.positions(ids[keep])
        ok = t >= 0
        src.append(np.full(int(ok.sum()), s, dtype=np.int64))
        dst.append(t[ok])
        sim.append(sims[keep][ok].astype(np.float32))
    if not src:
        z = np.zeros(0, dtype=np.int64)
        return SimilarityEdges(z, z, np.zeros(0, np.float32), np.zeros(0, np.int32))
    source = np.concatenate(src)
    return SimilarityEdges(source, np.concatenate(dst), np.concatenate(sim), np.zeros(source.size, np.int32))


def _special_reports(special: dict, payload, cfg: RecommenderConfig) -> dict:
    out = {}
    rows = []
    for n, task_id in sorted(special["foldin"].items()):
        p = payload(task_id)
        if p is None:
            continue
        cold, fold = point_metrics(p["a"]), point_metrics(p["b"])
        rows.append({"n": n, "cold_start": cold[PRIMARY], "fold_in": fold[PRIMARY], "users": cold["users"],
                     "diff": paired(p["a"], p["b"]),
                     "cold_recall": cold["recall_at_10"]["mean"], "fold_recall": fold["recall_at_10"]["mean"]})
    if rows:
        current = cfg.background.fold_in_min_ratings

        def not_worse(r):
            return not (r["diff"]["significant"] and r["diff"]["mean"] < 0)

        def better(r):
            return r["diff"]["significant"] and r["diff"]["mean"] > 0

        # Valid thresholds: from n on, fold-in is never significantly worse than cold start.
        valid = [r["n"] for i, r in enumerate(rows) if all(not_worse(x) for x in rows[i:])]
        crossover = next((r["n"] for i, r in enumerate(rows) if all(x["diff"]["mean"] >= 0 for x in rows[i:])), None)
        lower = [r["n"] for i, r in enumerate(rows) if r["n"] < current and better(r) and r["n"] in valid]
        if current not in valid:
            threshold = min((n for n in valid if n > current), default=None)
            verdict = "CHANGE" if threshold else "KEEP"
            reason = "Fold-in kém hơn có ý nghĩa thống kê tại ngưỡng hiện tại"
        elif lower:
            threshold, verdict = min(lower), "CHANGE"
            reason = "Fold-in tốt hơn có ý nghĩa thống kê ở ngưỡng nhỏ hơn"
        else:
            threshold, verdict = current, "KEEP"
            reason = "Không có chênh lệch có ý nghĩa thống kê buộc phải đổi ngưỡng"
        out["fold_in_min_ratings"] = {"points": rows, "threshold": threshold, "current": current,
                                      "valid_thresholds": valid, "mean_crossover": crossover,
                                      "verdict": verdict, "reason": reason}
    rows = []
    for n, task_id in sorted(special["refresh"].items()):
        p = payload(task_id)
        if p is None:
            continue
        stale, fresh = point_metrics(p["a"]), point_metrics(p["b"])
        diff = paired(p["a"], p["b"])
        rows.append({"new_interactions": n, "stale": stale[PRIMARY], "fresh": fresh[PRIMARY], "users": stale["users"],
                     "diff": diff, "relative_gain": round(diff["mean"] / max(stale[PRIMARY]["mean"], 1e-12), 4),
                     "jobs_per_1000_interactions": round(1000 / n, 1)})
    if rows:
        out["refresh_every_interactions"] = {"points": rows, "current": cfg.background.refresh_every_interactions}
    return out


def _mf_report(mf_ids: list, payload, resources: TuningResources, cfg: RecommenderConfig) -> dict:
    n_val = len(resources.validation)
    entries = []
    baseline_errors, baseline_ranking = None, None
    for entry, task_id in mf_ids:
        p = payload(task_id)
        if p is None:
            continue
        cf = {**{k: getattr(cfg.cf, k) for k in ("factors", "reg", "bias_reg_user", "bias_reg_item", "init_std", "seed")},
              **entry["cf"]}
        errors = p["errors"].astype(np.float64)
        rmse_curve = [h.get("validation_rmse") for h in p["history"]]
        row = {"series": entry["series"], "cf": cf, "rmse": round(float(np.sqrt(errors.mean())), 5),
               "best_iteration": p["best_iteration"], "seconds": p["seconds"],
               "iterations_run": len(p["history"]), "curve": [round(v, 5) for v in rmse_curve if v is not None],
               "train_curve": [round(h["train_rmse"], 5) for h in p["history"]], "_errors": errors}
        if p.get("ranking"):
            row["ranking"] = point_metrics(p["ranking"])
            row["_ranking_payload"] = p["ranking"]
        entries.append(row)
        if cf["factors"] == cfg.cf.factors and math.isclose(cf["reg"], cfg.cf.reg) and entry["series"] == "grid":
            baseline_errors = errors
            baseline_ranking = p.get("ranking")
    for row in entries:
        if baseline_errors is not None:
            d = row["_errors"] - baseline_errors          # MSE difference per rating (paired)
            se = float(d.std(ddof=1) / math.sqrt(d.size))
            row["mse_diff"] = {"mean": round(float(d.mean()), 6), "low": round(float(d.mean() - 1.96 * se), 6),
                               "high": round(float(d.mean() + 1.96 * se), 6)}
        if row.get("_ranking_payload") is not None and baseline_ranking is not None:
            row["ranking_diff"] = paired(baseline_ranking, row["_ranking_payload"])
        row.pop("_errors", None)
        row.pop("_ranking_payload", None)
    grid = [r for r in entries if r["series"] == "grid"]
    current = next((r for r in grid if r["cf"]["factors"] == cfg.cf.factors and math.isclose(r["cf"]["reg"], cfg.cf.reg)),
                   None)
    decision = None
    if grid and current:
        best = min(grid, key=lambda r: r["rmse"])
        # RMSE differences below RMSE_PRACTICAL are ties; ties are broken by the ranking
        # metric (the system's objective): move only on a significant NDCG@10 gain.
        ties = [r for r in grid if r["rmse"] - best["rmse"] < RMSE_PRACTICAL]
        ranked = [r for r in ties if r.get("ranking_diff")]
        if current in ties:
            better = [r for r in ranked if r["ranking_diff"]["significant"] and r["ranking_diff"]["mean"] > 0]
            chosen = max(better, key=lambda r: r["ranking_diff"]["mean"]) if better else current
        else:
            chosen = max(ranked, key=lambda r: r["ranking"][PRIMARY]["mean"]) if ranked else best
        decision = {"best": {"factors": best["cf"]["factors"], "reg": best["cf"]["reg"], "rmse": best["rmse"]},
                    "selected": {"factors": chosen["cf"]["factors"], "reg": chosen["cf"]["reg"], "rmse": chosen["rmse"]},
                    "ties": [{"factors": r["cf"]["factors"], "reg": r["cf"]["reg"], "rmse": r["rmse"]} for r in ties],
                    "verdict": "KEEP" if chosen is current else "CHANGE"}
    series_decisions = {}
    if current is not None:
        for name in ("bias_reg_user", "bias_reg_item", "init_std"):
            rows = [r for r in entries if r["series"] == name]
            if not rows:
                continue
            best_row = min(rows + [current], key=lambda r: r["rmse"])
            change = best_row is not current and current["rmse"] - best_row["rmse"] >= RMSE_PRACTICAL
            guard = best_row.get("ranking_diff")
            note = ""
            if change and guard is None:
                change, note = False, "RMSE tốt hơn nhưng chưa kiểm tra NDCG@10"
            elif change and guard["significant"] and guard["mean"] < 0:
                change, note = False, "RMSE tốt hơn nhưng NDCG@10 giảm có ý nghĩa thống kê"
            series_decisions[name] = {"current": getattr(cfg.cf, name), "current_rmse": current["rmse"],
                                      "best": best_row["cf"][name], "best_rmse": best_row["rmse"],
                                      "ranking_diff": guard, "note": note,
                                      "verdict": "CHANGE" if change else "KEEP"}
        seeds = [r for r in entries if r["series"] == "seed"]
        if seeds:
            values = [current["rmse"]] + [r["rmse"] for r in seeds]
            series_decisions["seed"] = {"seeds": [cfg.cf.seed] + [r["cf"]["seed"] for r in seeds], "rmse": values,
                                        "mean": round(float(np.mean(values)), 5), "sd": round(float(np.std(values, ddof=1)), 6),
                                        "range": round(float(max(values) - min(values)), 6), "verdict": "KEEP"}
        long_run = next((r for r in entries if r["series"] == "iterations"), None)
        if long_run and len(long_run["curve"]) >= cfg.cf.iterations:
            curve = long_run["curve"]
            at_cap = curve[cfg.cf.iterations - 1]
            best_i = int(np.argmin(curve))
            series_decisions["iterations"] = {"cap": cfg.cf.iterations, "rmse_at_cap": at_cap,
                                              "best_rmse": curve[best_i], "best_iteration": best_i + 1,
                                              "gain_after_cap": round(at_cap - curve[best_i], 6),
                                              "verdict": "CHANGE" if at_cap - curve[best_i] >= RMSE_PRACTICAL else "KEEP"}
    return {"validation_ratings": n_val, "entries": entries, "decision": decision, "series": series_decisions}


def recommended_overrides(report: dict) -> dict:
    out = {}
    for key, sweep in report["sweeps"].items():
        if sweep.get("decides", True) and sweep.get("decision", {}).get("verdict") == "CHANGE":
            out.update(sweep["points"][sweep["decision"]["selected_index"]]["overrides"])
    special = report.get("special") or {}
    fold = special.get("fold_in_min_ratings")
    if fold and fold.get("verdict") == "CHANGE" and fold.get("threshold"):
        out["background.fold_in_min_ratings"] = fold["threshold"]
    mf = report.get("mf") or {}
    decision = mf.get("decision") or {}
    if decision.get("verdict") == "CHANGE":
        out["cf.factors"] = decision["selected"]["factors"]
        out["cf.reg"] = decision["selected"]["reg"]
    for name, item in (mf.get("series") or {}).items():
        if item.get("verdict") != "CHANGE":
            continue
        if name == "iterations":
            out["cf.iterations"] = int(item["best_iteration"])
        elif "best" in item:
            out[f"cf.{name}"] = item["best"]
    return out


CF_KEYS = ("factors", "iterations", "reg", "bias_reg_user", "bias_reg_item", "init_std", "seed", "early_stopping")
SIM_KEYS = ("top_k", "shrinkage", "min_common", "content_year_scale")


def world_for_config(world: EvalWorld, resources: TuningResources | None, built: RecommenderConfig,
                     target: RecommenderConfig, dense: dict, log=print) -> EvalWorld:
    """The tuning world as it would be built with ``target`` (from one built with ``built``)."""
    from src.recommendation.features import item_cf_dense
    from src.recommendation.evaluation.tuning import world_with_neighbours

    w = world
    if resources is not None and any(getattr(built.cf, k) != getattr(target.cf, k) for k in CF_KEYS):
        log("  retraining the tuning model for the target CF configuration...")
        model, _ = train_world_model(resources, target.cf)
        w = world_with_model(w, model)
    if built.quality != target.quality:
        w = replace(w, catalog=catalog_with_quality(w.catalog, target.quality))
    if any(getattr(built.similarity, k) != getattr(target.similarity, k) for k in SIM_KEYS):
        if resources is not None:
            if "matrices" not in dense:
                train = resources.train
                users = np.unique(train.user_id)
                dense["matrices"] = item_cf_dense(np.searchsorted(users, train.user_id), w.catalog.positions(train.movie_id),
                                                  train.rating, users.size, w.catalog.n_movies)
            resources.dense = dense["matrices"]
            w = world_with_neighbours(w, resources, target.similarity)
            resources.dense = None
        else:  # new-movie world: only the CONTENT edges can be rebuilt
            content = content_similarities(w.catalog.movie_genres, w.catalog.release_years, w.catalog.popularity,
                                           target.similarity)
            w = replace(w, neighbours=neighbours_from_edges(w.catalog, _items_item_edges(w), content))
    return w


def validate_combination(report: dict, overrides: dict | None = None, cache_dir: Path | None = None,
                         workers: int = 2, base_config: dict | None = None, log=print) -> dict:
    """Paired VALIDATION check of all changes together against the original configuration.

    One-at-a-time sweeps ignore interactions between parameters, so the cumulative
    changes are evaluated together on *all* known-user cases, the simulated new users
    and the new-movie world before TEST is touched.
    """
    from src.core.config import ARTIFACT_DIR

    cache_dir = Path(cache_dir or Path(ARTIFACT_DIR) / "experiments" / "cache")
    if overrides is None:
        overrides = report.get("cumulative_overrides") or report.get("recommended_overrides") or {}
    overrides = dict(overrides)
    base = RecommenderConfig.from_dict(base_config or report.get("original_config") or report["current_config"])
    combined = base.with_overrides(overrides)
    built = RecommenderConfig.from_dict(report["current_config"])     # configuration the cache was built with
    with open(cache_dir / "world_main.pkl", "rb") as fh:
        world = pickle.load(fh)
    with open(cache_dir / "resources.pkl", "rb") as fh:
        resources = pickle.load(fh)
    known = [i for i, c in enumerate(world.cases) if not c.cold]
    cold = [i for i, c in enumerate(world.cases) if c.cold]
    dense: dict = {}
    for name, target in (("world_val_base", base), ("world_val_combined", combined)):
        _dump(cache_dir, name, world_for_config(world, resources, built, target, dense, log))
    dense.clear()
    _dump(cache_dir, "config_val_base", base)
    _dump(cache_dir, "config_val_combined", combined)
    tasks = []
    for pop, ids in (("known", known), ("cold", cold)):
        for label in ("baseline", "combined"):
            tasks.append({"id": len(tasks) + 1, "type": "eval", "case_ids": ids, "variants": ["M1", "M2", "M3", "M4"],
                          "world": "world_val_base" if label == "baseline" else "world_val_combined",
                          "config": "config_val_base" if label == "baseline" else "config_val_combined",
                          "population": pop, "label": label})
    del world
    if (cache_dir / "world_items.pkl").exists():
        with open(cache_dir / "world_items.pkl", "rb") as fh:
            iworld = pickle.load(fh)
        items_ids = [i for i, c in enumerate(iworld.cases) if not c.cold][:2500]
        for name, target in (("world_items_val_base", base), ("world_items_val_combined", combined)):
            _dump(cache_dir, name, world_for_config(iworld, None, built, target, {}, log))
        del iworld
        for label in ("baseline", "combined"):
            tasks.append({"id": len(tasks) + 1, "type": "eval", "case_ids": items_ids, "variants": ["M1", "M2", "M3", "M4"],
                          "world": "world_items_val_base" if label == "baseline" else "world_items_val_combined",
                          "config": "config_val_base" if label == "baseline" else "config_val_combined",
                          "population": "items", "label": label})
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(cache_dir),)) as pool:
        for res in pool.map(run_task, tasks):
            if not res["ok"]:
                raise RuntimeError(f"{res['error']}: {res.get('trace', '')}")
            results[res["id"]] = res["payload"]
            log(f"  combination task {res['id']}/{len(tasks)} done ({res['seconds']}s)")
    out = {"overrides": overrides, "base_config": base.to_dict(), "populations": {}}
    for pop in ("known", "cold", "items"):
        pair = {t["label"]: results[t["id"]] for t in tasks if t["population"] == pop}
        if len(pair) < 2:
            continue
        entry = {"cases": int(len(pair["baseline"]["case_index"]))}
        for variant in ("M1", "M2", "M3", "M4"):
            entry[variant] = {
                "baseline": point_metrics(pair["baseline"], variant),
                "combined": point_metrics(pair["combined"], variant),
                "diff": {m: paired(pair["baseline"], pair["combined"], m, variant)
                         for m in ("ndcg_at_10", "recall_at_10", "novelty", "exploration_share")},
            }
        out["populations"][pop] = entry
    return out


def save_report(db, report: dict, log=print) -> int:
    """Store the study as an ml.model_runs row (model_name = parameter_study) + JSON artifact."""
    from src.core.config import ARTIFACT_DIR
    from src.models.model_run import ModelRun

    now = datetime.now(timezone.utc)
    run = ModelRun(model_name="parameter_study", model_version="validation-v1", dataset_id=report["dataset_id"],
                   parameters={"protocol": report["protocol"], "round": report.get("round", 1),
                               "base_overrides": report.get("base_overrides", {}),
                               "recommended_overrides": report["recommended_overrides"],
                               "cumulative_overrides": report.get("cumulative_overrides", report["recommended_overrides"])},
                   metrics={"summary": summary_of(report)}, status="COMPLETED", started_at=now, completed_at=now)
    db.add(run)
    db.commit()
    report["study_id"] = run.model_run_id
    out = Path(ARTIFACT_DIR) / "experiments" / f"parameter_study_{run.model_run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, default=_json_default), encoding="utf-8")
    run.artifact_path = str(out)
    db.commit()
    log(f"Parameter study stored as model run {run.model_run_id}: {out}")
    return run.model_run_id


def summary_of(report: dict) -> dict:
    sweeps = report.get("sweeps", {})
    return {"sweeps": len(sweeps),
            "changed": [k for k, s in sweeps.items() if s.get("decision", {}).get("verdict") == "CHANGE"],
            "recommended_overrides": report.get("recommended_overrides", {})}


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serialisable: {type(obj)}")
