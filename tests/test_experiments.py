"""Unit tests of the shared evaluation protocol and the parameter study helpers (no database)."""

from dataclasses import replace

import numpy as np
import pytest

from src.recommendation.collaborative_filtering.mf import train_mf
from src.recommendation.config import RecommenderConfig, SignalConfig, Variant
from src.recommendation.data.loaders import EVENT_CODES
from src.recommendation.evaluation import experiments as E
from src.recommendation.evaluation.protocol import (
    EvalResult,
    EvalWorld,
    UserCase,
    case_targets,
    evaluate,
    long_term_values,
    paired_difference,
    summarize,
)
from src.recommendation.features import (
    bayesian_average,
    item_cf_dense,
    item_cf_edges_from_dense,
    item_cf_similarities,
)
from src.recommendation.signals import long_term_signal
from tests.factories import make_catalog


# ------------------------------------------------------------- vectorised helpers
def test_long_term_values_match_scalar_signal():
    sig = SignalConfig()
    names = ["RATING", "RATING", "LIKE", "DISLIKE", "VIEW", "CLICK"]
    events = np.array([EVENT_CODES[n] for n in names], dtype=np.int8)
    ratings = np.array([4.5, 1.0, np.nan, np.nan, np.nan, np.nan])
    expected = [long_term_signal(n, None if np.isnan(r) else r, sig) for n, r in zip(names, ratings)]
    np.testing.assert_allclose(long_term_values(events, ratings, sig), expected)


def test_dense_item_cf_matches_blockwise_implementation():
    rng = np.random.default_rng(3)
    n_users, n_movies = 80, 40
    pairs = {(int(u), int(m)) for u, m in zip(rng.integers(0, n_users, 900), rng.integers(0, n_movies, 900))}
    users = np.array([p[0] for p in pairs])
    movies = np.array([p[1] for p in pairs])
    ratings = rng.integers(1, 6, users.size).astype(float)
    for cfg in (RecommenderConfig().similarity, replace(RecommenderConfig().similarity, shrinkage=0.0, min_common=1,
                                                                top_k=5)):
        ref = item_cf_similarities(users, movies, ratings, n_users, n_movies, cfg)
        raw, common = item_cf_dense(users, movies, ratings, n_users, n_movies)
        got = item_cf_edges_from_dense(raw, common, cfg)
        np.testing.assert_array_equal(got.source, ref.source)
        np.testing.assert_array_equal(got.target, ref.target)
        np.testing.assert_allclose(got.similarity, ref.similarity, rtol=1e-6)


def test_catalog_positions_vectorised():
    catalog = make_catalog(n_per_genre=5)
    ids = [3, 1, 999, -4, int(catalog.movie_ids[-1])]
    expected = [catalog.movie_index.get(i, -1) for i in ids]
    assert catalog.positions(ids).tolist() == expected
    assert catalog.positions(np.array(ids)).tolist() == expected
    assert catalog.mask_of({3, 1, 999}).sum() == 2


def test_bayesian_average_without_prior_or_data_falls_back_to_mean():
    q = bayesian_average([0, 10], [np.nan, 4.0], 3.5, 0.0)
    np.testing.assert_allclose(q, [3.5, 4.0])


# ------------------------------------------------------------------ statistics
def _result(values, ids=None):
    r = EvalResult(case_index=list(ids if ids is not None else range(len(values))))
    r.values = {"M4": {"ndcg_at_10": np.asarray(values, dtype=float)}}
    return r


def test_paired_difference_uses_common_cases_and_flags_significance():
    rng = np.random.default_rng(0)
    base = rng.random(400)
    better = _result(base + 0.05 + rng.normal(0, 0.01, 400))
    same = _result(base + rng.normal(0, 0.01, 400))
    d = paired_difference(_result(base), better, "M4", "ndcg_at_10")
    assert d["n"] == 400 and d["mean"] == pytest.approx(0.05, abs=0.005) and d["significant"]
    assert not paired_difference(_result(base), same, "M4", "ndcg_at_10")["significant"]
    partial = paired_difference(_result(base), _result(base[:10], ids=range(10)), "M4", "ndcg_at_10")
    assert partial["n"] == 10 and partial["mean"] == 0.0


def _point(label, ndcg, diff_mean, significant, coverage=0.3, novelty=0.3, share=0.2, feasible=True):
    return {"label": label, "metrics": {"ndcg_at_10": {"mean": ndcg}, "catalog_coverage": {"mean": coverage},
                                        "novelty": {"mean": novelty}, "exploration_share": {"mean": share}},
            "diff": {"mean": diff_mean, "low": diff_mean - 0.001, "high": diff_mean + 0.001,
                     "significant": significant}, "feasible": feasible}


def test_decide_keeps_current_without_significant_gain():
    sweep = E.Sweep("x.y", [1, 2, 3], "ranking", "G", "t")
    points = [_point("1", 0.050, 0.0, False), _point("2", 0.051, 0.001, False), _point("3", 0.049, -0.001, False)]
    d = E.decide(sweep, points, 0)
    assert d["verdict"] == "KEEP" and d["selected_index"] == 0
    # Significant at 95% but not after the Bonferroni correction for 2 comparisons -> keep.
    points[1]["diff"] = {"mean": 0.001, "low": 0.0000196, "high": 0.00198, "significant": True}
    assert E.decide(sweep, points, 0)["verdict"] == "KEEP"
    points[1]["diff"] = {"mean": 0.004, "low": 0.003, "high": 0.005, "significant": True}
    d = E.decide(sweep, points, 0)
    assert d["verdict"] == "CHANGE" and d["selected_index"] == 1 and d["comparisons"] == 2


def test_bonferroni_interval_widens_with_comparisons():
    diff = {"mean": 0.002, "low": 0.001, "high": 0.003}
    one, five = E.adjusted(diff, 1), E.adjusted(diff, 5)
    assert one["low"] == pytest.approx(0.001, abs=1e-6) and one["significant"]
    assert five["low"] < one["low"] and five["z"] == pytest.approx(2.576, abs=1e-3)


def test_ties_prefer_the_current_value():
    sweep = E.Sweep("x.y", [0, 1, 2], "ranking", "G", "t")
    points = [_point("0", 0.05, 0.0, False), _point("1", 0.05, 0.0, False), _point("2", 0.05, 0.0, False)]
    assert E.decide(sweep, points, 1)["selected_index"] == 1


def test_feasibility_enforces_design_constraints():
    sweep = E.Sweep("ranking.exploration_slots", [0, 1, 2], "ranking", "G", "t", min_value=2)
    ref = _point("2", 0.05, 0, False)["metrics"]
    assert E.feasibility(sweep, 1, _point("1", 0.06, 0, False)["metrics"], ref)[0] is False
    low_cov = _point("2", 0.06, 0, False, coverage=0.28)["metrics"]
    ok, why = E.feasibility(E.Sweep("a.b", [1], "ranking", "G", "t"), 1, low_cov, ref)
    assert not ok and "Coverage" in why
    low_share = _point("2", 0.06, 0, False, share=0.1)["metrics"]
    assert E.feasibility(E.Sweep("a.b", [1], "ranking", "G", "t"), 1, low_share, ref)[0] is False


def test_log_density_valley_separates_two_modes():
    rng = np.random.default_rng(1)
    within = 10 ** rng.normal(1.3, 0.4, 20000)       # ~20 s
    between = 10 ** rng.normal(5.0, 0.5, 2000)       # ~1 day
    valley = E.log_density_valley(np.concatenate([within, between]))
    assert 5 <= valley["valley_minutes"] <= 600


def test_registry_contains_current_values_and_known_keys():
    cfg = RecommenderConfig()
    flat = {f"{s}.{k}" for s, d in cfg.to_dict().items() for k in d}
    for sweep in E.sweep_registry():
        E.default_index(sweep, cfg)  # raises if the current value is missing
        for value in sweep.values:
            assert set(sweep.overrides(value)) <= flat, sweep.key
        cfg.with_overrides(sweep.overrides(sweep.values[0]))  # every override is valid


# ------------------------------------------------------------------- protocol
def _tiny_world():
    catalog = make_catalog(n_per_genre=20)
    rng = np.random.default_rng(7)
    users = np.repeat(np.arange(1, 41), 25)
    movies = rng.integers(1, catalog.n_movies + 1, users.size)
    ratings = rng.integers(1, 6, users.size).astype(float)
    cfg = RecommenderConfig().with_overrides({"cf.factors": 4, "cf.iterations": 3, "pools.preference_size": 40,
                                              "pools.exploration_size": 20})
    model, _ = train_mf(users, movies, ratings, cfg.cf)
    catalog = replace(catalog, has_cf=np.isin(catalog.movie_ids, model.item_ids))
    cases = []
    for u in range(1, 11):
        h = rng.choice(catalog.movie_ids, 15, replace=False)
        s = rng.choice(np.setdiff1d(catalog.movie_ids, h), 8, replace=False)
        times = 1_000_000 + np.arange(8) * 60
        times[3:] += 10 * 3600                         # a long break after the third event
        cases.append(UserCase(user_id=u, h_movies=h, h_events=np.zeros(15, dtype=np.int8),
                              h_ratings=rng.integers(1, 6, 15).astype(float), s_movies=s,
                              s_ratings=np.array([5, 5, 4, 5, 4, 5, 4, 5], dtype=float), s_times=times,
                              segment="few_interactions(<50)"))
    return EvalWorld(catalog=catalog, model=model, neighbours={}, cases=cases), cfg


def test_evaluate_returns_paired_per_case_metrics_and_summary():
    world, cfg = _tiny_world()
    result = evaluate(world, cfg, variants=(Variant.M1, Variant.M4), context_size=4)
    assert result.case_index == list(range(10))
    for variant in ("M1", "M4"):
        assert result.array(variant, "ndcg_at_10").shape == (10,)
    summary = summarize(result, world.catalog.n_movies)
    assert summary["M4"]["users"] == 10 and "catalog_coverage" in summary["M4"]
    assert summary["M1"]["exploration_share"] == 0.0
    cache = {}
    again = evaluate(world, cfg, variants=(Variant.M4,), context_size=4, generation_cache=cache)
    assert len(cache) == 10
    np.testing.assert_allclose(again.array("M4", "ndcg_at_10"), result.array("M4", "ndcg_at_10"))


def test_session_split_follows_timeout():
    world, cfg = _tiny_world()
    case = world.cases[0]
    c, targets = case_targets(case, 4)
    assert c == 4 and targets
    joined = evaluate(world, cfg, variants=(Variant.M4,), case_ids=[0], context_size=4)
    split = evaluate(world, cfg, variants=(Variant.M4,), case_ids=[0], context_size=4, split_sessions=True)
    no_split = evaluate(world, cfg.with_overrides({"session.timeout_minutes": 1e6}), variants=(Variant.M4,),
                        case_ids=[0], context_size=4, split_sessions=True)
    np.testing.assert_allclose(no_split.array("M4", "ndcg_at_10"), joined.array("M4", "ndcg_at_10"))
    assert split.case_index == [0]


def test_extra_excluded_movies_never_recommended():
    world, cfg = _tiny_world()
    base = evaluate(world, cfg, variants=(Variant.M4,), case_ids=[1], context_size=4)
    top = base.lists["M4"][0]
    world.cases[1] = replace(world.cases[1], extra_excluded=np.array(top[:3]))
    again = evaluate(world, cfg, variants=(Variant.M4,), case_ids=[1], context_size=4)
    assert not set(top[:3]) & set(again.lists["M4"][0])
