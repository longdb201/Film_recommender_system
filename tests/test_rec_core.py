"""Unit tests of the pure recommendation algorithms (no database)."""

import numpy as np
import pytest

from src.recommendation.catalog import minmax
from src.recommendation.collaborative_filtering.mf import MFModel, train_mf
from src.recommendation.config import CFConfig, ProfileConfig, RecommenderConfig, SignalConfig
from src.recommendation.data.dataset_builder import (
    SIMULATION,
    TEST,
    TRAIN,
    VALIDATION,
    SplitConfig,
    assign_splits,
)
from src.recommendation.features import (
    bayesian_average,
    compute_quality,
    content_similarities,
    genre_jaccard,
    item_cf_similarities,
)
from src.recommendation.profiles import (
    DISINTERESTED,
    INTERESTED,
    UNKNOWN,
    WEAK_INTEREST,
    compute_profile,
    smooth_and_classify,
)
from src.recommendation.signals import long_term_signal, session_signal
from tests.factories import make_catalog



# ------------------------------------------------------------------ signals
@pytest.mark.parametrize("rating,expected", [(5, 1.0), (4, 0.5), (3, 0.0), (2, -0.5), (1, -1.0)])
def test_long_term_signal_keeps_intensity(rating, expected):
    assert long_term_signal("RATING", rating, SignalConfig()) == expected


@pytest.mark.parametrize("rating,expected", [(5, 1.0), (4, 1.0), (3, 0.0), (2, 0.0), (1, -1.0)])
def test_session_signal_is_discrete(rating, expected):
    # Default thresholds chosen on VALIDATION: >= 3.5 -> +1, <= 1.5 -> -1 (2 stars are neutral).
    assert session_signal("RATING", rating, SignalConfig()) == expected


def test_session_signal_thresholds_are_configurable():
    cfg = SignalConfig(positive_threshold=3.5, negative_threshold=2.5)
    assert [session_signal("RATING", r, cfg) for r in (5, 4, 3, 2, 1)] == [1.0, 1.0, 0.0, -1.0, -1.0]
    assert session_signal("RATING", 2.5, cfg) == -1.0 and session_signal("RATING", 3.0, cfg) == 0.0


def test_implicit_events_and_missing_rating():
    cfg = SignalConfig()
    assert session_signal("LIKE", None, cfg) == 1.0
    assert session_signal("DISLIKE", None, cfg) == -1.0
    assert 0 < long_term_signal("VIEW", None, cfg) < long_term_signal("LIKE", None, cfg)
    with pytest.raises(ValueError):
        long_term_signal("RATING", None, cfg)


# ------------------------------------------------------------------ config
def test_config_round_trip_and_overrides():
    cfg = RecommenderConfig().with_overrides({"ranking.gamma": 0.3, "pools.preference_size": 100})
    assert cfg.ranking.gamma == 0.3 and cfg.pools.preference_size == 100
    assert RecommenderConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(KeyError):
        RecommenderConfig().with_overrides({"ranking.unknown": 1})


# --------------------------------------------------------------- MF / SVD
def _synthetic_ratings(n_users=120, n_items=80, k=3, density=0.3, seed=1):
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.8, (n_users, k))
    Q = rng.normal(0, 0.8, (n_items, k))
    item_bias = rng.normal(0, 0.4, n_items)
    users, items, ratings = [], [], []
    for u in range(n_users):
        for i in range(n_items):
            if rng.random() < density:
                users.append(u + 1)
                items.append(i + 1001)
                ratings.append(float(np.clip(3.5 + item_bias[i] + P[u] @ Q[i] + rng.normal(0, 0.2), 1, 5)))
    return np.array(users), np.array(items), np.array(ratings)


def test_mf_learns_and_beats_global_mean():
    users, items, ratings = _synthetic_ratings()
    mask = np.random.default_rng(0).random(ratings.size) < 0.85
    cfg = CFConfig(factors=8, iterations=12, reg=0.05, early_stopping=True)
    model, best = train_mf(users[mask], items[mask], ratings[mask], cfg,
                           validation=(users[~mask], items[~mask], ratings[~mask]))
    val = [h["validation_rmse"] for h in model.history]
    baseline = float(np.sqrt(np.mean((ratings[~mask] - ratings[mask].mean()) ** 2)))
    assert 1 <= best <= 12
    assert min(val) < 0.7 * baseline
    assert model.history[0]["train_rmse"] > model.history[best - 1]["train_rmse"]


def test_mf_fold_in_matches_training_solution_and_round_trips(tmp_path):
    users, items, ratings = _synthetic_ratings(seed=3)
    model, _ = train_mf(users, items, ratings, CFConfig(factors=6, iterations=10, early_stopping=False))
    user = int(users[0])
    rows = users == user
    bias, factors = model.fold_in(items[rows], ratings[rows])
    trained_bias, trained = model.user_vector(user)
    # Fold-in solves the same ridge problem as the ALS user step.
    assert abs(bias - trained_bias) < 0.05
    assert np.corrcoef(factors, trained)[0, 1] > 0.98
    path = model.save(tmp_path / "model.npz")
    loaded = MFModel.load(path)
    np.testing.assert_allclose(loaded.score_items(bias, factors), model.score_items(bias, factors), atol=1e-4)


# ---------------------------------------------------------------- features
def test_bayesian_average_shrinks_small_samples():
    q = bayesian_average([0, 5, 5000], [np.nan, 5.0, 5.0], global_mean=3.5, m=50)
    assert q[0] == pytest.approx(3.5)
    assert 3.5 < q[1] < q[2] < 5.0


def test_quality_stats_and_eligibility():
    stats = compute_quality(np.array([0, 0, 0, 1]), np.array([5.0, 5.0, 4.0, 1.0]), 3, 10,
                            RecommenderConfig().quality)
    assert stats.rating_count.tolist() == [3, 1, 0]
    assert stats.novelty[2] == pytest.approx(1.0)
    assert not stats.eligible.any()  # fewer than 20 ratings


def test_genre_jaccard_definition():
    movie_genres = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=bool)
    jac = genre_jaccard(movie_genres)
    assert jac[0, 1] == pytest.approx(1 / 3)  # {m0} / {m0, m1, m2}
    assert jac[0, 2] == 0.0 and jac[1, 2] == pytest.approx(1 / 2)
    np.testing.assert_allclose(np.diag(jac), 1.0)


def test_item_cf_similarity_finds_co_liked_items():
    rng = np.random.default_rng(5)
    users, movies, ratings = [], [], []
    for u in range(60):
        taste = u % 2
        for m in range(6):
            liked = (m < 3) == (taste == 0)
            users.append(u)
            movies.append(m)
            ratings.append(5.0 if liked else 1.0 + rng.random())
    edges = item_cf_similarities(np.array(users), np.array(movies), np.array(ratings), 60, 6,
                                 RecommenderConfig().similarity)
    top_of_0 = edges.target[(edges.source == 0) & (edges.rank == 1)][0]
    assert top_of_0 in (1, 2)
    assert (edges.similarity > 0).all()


def test_content_similarity_prefers_same_genres():
    catalog = make_catalog(n_per_genre=10)
    edges = content_similarities(catalog.movie_genres, catalog.release_years, catalog.popularity,
                                 RecommenderConfig().similarity)
    first = edges.target[edges.source == 0][0]
    assert (catalog.movie_genres[first] & catalog.movie_genres[0]).any()


# ---------------------------------------------------------------- profiles
def test_profile_smoothing_formula_and_statuses():
    cfg = ProfileConfig(smoothing_k=5, min_known_interactions=3, interested_threshold=0.35,
                        disinterested_threshold=0.1)
    baseline = np.array([0.3, 0.3, 0.3, 0.3])
    raw, smoothed, weight, status = smooth_and_classify(
        np.array([10.0, -8.0, 1.0, 1.0]), np.array([10, 10, 1, 4]), baseline, cfg)
    assert smoothed[0] == pytest.approx(10 / 15 * 1.0 + 5 / 15 * 0.3)
    assert status.tolist() == [INTERESTED, DISINTERESTED, UNKNOWN, WEAK_INTEREST]
    assert weight[2] == pytest.approx(1 / 6)


def test_unknown_is_not_disinterested_and_onboarding_counts():
    cfg = ProfileConfig()
    baseline = np.full(3, 0.3)
    empty = compute_profile(np.zeros((0, 3), bool), np.zeros(0), baseline, cfg)
    assert (empty.status == UNKNOWN).all()
    assert np.allclose(empty.smoothed, baseline)  # no penalty for unseen genres
    onboard = compute_profile(np.zeros((0, 3), bool), np.zeros(0), baseline, cfg,
                              onboarding_genres=np.array([True, False, False]))
    assert onboard.status[0] == INTERESTED and onboard.status[1] == UNKNOWN


# ----------------------------------------------------------- dataset split
def test_per_user_chronological_split():
    rng = np.random.default_rng(0)
    ids, users, stamps = [], [], []
    next_id = 1
    for user in range(1, 31):
        n = int(rng.integers(20, 60))
        times = np.sort(rng.integers(0, 10_000, n))
        for t in rng.permutation(times):
            ids.append(next_id)
            users.append(user)
            stamps.append(int(t))
            next_id += 1
    ids, users, stamps = np.array(ids), np.array(users), np.array(stamps)
    codes, holdout = assign_splits(ids, users, stamps, SplitConfig(holdout_users=3, seed=7))
    assert holdout.size == 3
    assert (codes[np.isin(users, holdout)] == SIMULATION).all()
    for user in set(users.tolist()) - set(holdout.tolist()):
        rows = users == user
        order = np.lexsort((ids[rows], stamps[rows]))
        seq = codes[rows][order]
        assert (np.diff(seq) >= 0).all()  # TRAIN < VALIDATION < TEST < SIMULATION in time
        n = rows.sum()
        assert abs((seq == SIMULATION).sum() - 0.3 * n) <= 1
        assert (seq == TRAIN).sum() >= (seq == TEST).sum() >= (seq == VALIDATION).sum() - 1
    total = np.bincount(codes, minlength=4) / codes.size
    assert 0.25 < total[SIMULATION] < 0.45


def test_minmax_constant_input():
    assert minmax(np.array([2.0, 2.0])).tolist() == [0.5, 0.5]
    assert minmax(np.array([1.0, 3.0])).tolist() == [0.0, 1.0]
