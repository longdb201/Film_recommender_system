"""Unit tests of candidate generation, session logic, ranking and metrics."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.recommendation.candidate_generation.pools import (
    ADJACENT,
    DISTANT,
    UNEXPLORED,
    cold_start_pool,
    exploration_pool,
    preference_pool,
)
from src.recommendation.config import RecommenderConfig, Variant
from src.recommendation.evaluation import metrics as M
from src.recommendation.profiles import INTERESTED, UNKNOWN, GenreProfile
from src.recommendation.ranking.ranker import EXPLORATION, NEW, PREFERENCE, RankCandidate, rank
from src.recommendation.session.refresh import mark_refreshed, refresh_exploration, should_refresh
from src.recommendation.session.state import (
    SessionCandidateRow,
    SessionEvent,
    SessionState,
    adaptive_weights,
    apply_event,
    session_scores,
)
from tests.factories import make_catalog

UTC = timezone.utc
T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def small_cfg(**overrides) -> RecommenderConfig:
    base = {"pools.preference_size": 40, "pools.exploration_size": 30, "pools.adjacent_threshold": 0.05,
            "pools.distant_threshold": 0.04}
    base.update(overrides)
    return RecommenderConfig().with_overrides(base)


def profile_with(catalog, interested=(), counts=None) -> GenreProfile:
    profile = GenreProfile.empty(catalog.genre_baseline)
    for g in interested:
        profile.status[g] = INTERESTED
        profile.smoothed[g] = 0.8
        profile.counts[g] = 20
    if counts is not None:
        profile.counts[:] = counts
    return profile


# ------------------------------------------------------------- pools
def test_preference_pool_excludes_interacted_and_limits_size():
    catalog = make_catalog()
    cfg = small_cfg()
    predicted = np.linspace(1, 5, catalog.n_movies)
    excluded = np.zeros(catalog.n_movies, bool)
    excluded[-5:] = True  # the best predicted movies were already watched
    pool = preference_pool(predicted, excluded, catalog, cfg)
    assert len(pool) == 40
    assert not excluded[pool.positions].any()
    assert (np.diff(pool.base_scores) <= 0).all()


def test_exploration_pool_groups_quotas_and_filters():
    catalog = make_catalog(n_per_genre=40)
    cfg = small_cfg()
    profile = profile_with(catalog, interested=[0])  # Action only; other genres UNKNOWN
    excluded = np.zeros(catalog.n_movies, bool)
    excluded[:10] = True
    pool = exploration_pool(profile, catalog, excluded, cfg)
    assert 0 < len(pool) <= 30
    assert set(pool.groups) <= {UNEXPLORED, ADJACENT, DISTANT}
    assert not excluded[pool.positions].any()
    assert catalog.eligible[pool.positions].all()  # quality gate
    assert len(set(pool.positions.tolist())) == len(pool)
    unexplored = [p for p, g in zip(pool.positions, pool.groups) if g == UNEXPLORED]
    # Unexplored movies spread over several unknown genres (round-robin).
    touched = {int(np.flatnonzero(catalog.movie_genres[p])[0]) for p in unexplored}
    assert len(touched) >= 3


def test_cold_start_pool_is_diverse_and_respects_onboarding():
    catalog = make_catalog()
    cfg = small_cfg()
    excluded = np.zeros(catalog.n_movies, bool)
    pool = cold_start_pool(catalog, excluded, cfg)
    genres = catalog.movie_genres[pool.positions].any(axis=0)
    assert genres.sum() == catalog.n_genres
    onboarding = np.zeros(catalog.n_genres, bool)
    onboarding[3] = True
    boosted = cold_start_pool(catalog, excluded, cfg, onboarding)
    top = boosted.positions[:10]
    assert catalog.movie_genres[top, 3].mean() > catalog.movie_genres[pool.positions[:10], 3].mean()


# ----------------------------------------------------------- session
def test_ema_updates_only_genres_of_the_movie():
    cfg = RecommenderConfig().session
    state = SessionState.new(4)
    mask = np.array([True, False, True, False])
    apply_event(state, mask, SessionEvent(1, 1.0, T0), cfg)
    assert state.genre_scores.tolist() == pytest.approx([0.3, 0.0, 0.3, 0.0])
    apply_event(state, mask, SessionEvent(2, -1.0, T0), cfg)
    assert state.genre_scores[0] == pytest.approx(0.7 * 0.3 - 0.3)
    assert state.genre_scores[1] == 0.0
    assert state.positive_count == 1 and state.interaction_count == 2


def test_refresh_trigger_requires_positive_signals_and_change():
    cfg = RecommenderConfig()
    state = SessionState.new(3)
    apply_event(state, np.array([True, False, False]), SessionEvent(1, 1.0, T0), cfg.session)
    assert not should_refresh(state, cfg).triggered  # only one positive interaction
    apply_event(state, np.array([True, False, False]), SessionEvent(2, 1.0, T0), cfg.session)
    decision = should_refresh(state, cfg)
    assert decision.triggered and decision.max_change >= cfg.session.refresh_min_change
    mark_refreshed(state)
    assert state.positives_since_refresh == 0
    assert not should_refresh(state, cfg).triggered


def test_refresh_replaces_bounded_number_and_keeps_floors():
    catalog = make_catalog(n_per_genre=60)
    cfg = small_cfg(**{"session.max_replacements": 5})
    profile = profile_with(catalog, interested=[2])
    excluded = np.zeros(catalog.n_movies, bool)
    pool = exploration_pool(profile, catalog, excluded, cfg)
    state = SessionState.new(catalog.n_genres)
    state.seed_candidates([
        SessionCandidateRow(int(catalog.movie_ids[p]), g, "INITIAL", float(s), 3.5, float(s))
        for p, g, s in zip(pool.positions, pool.groups, pool.base_scores)
    ])
    sci_fi = np.zeros(catalog.n_genres, bool)
    sci_fi[5] = True
    for k in range(3):
        apply_event(state, sci_fi, SessionEvent(9000 + k, 1.0, T0), cfg.session)
    assert should_refresh(state, cfg).triggered
    excl = excluded.copy()
    excl[pool.positions] = True
    before_ids = state.candidate_ids()
    result = refresh_exploration(state, profile, catalog, np.zeros(catalog.n_movies, bool),
                                 lambda pos: np.full(len(pos), 3.7), cfg)
    assert 0 < result.replaced <= 5
    assert 5 in result.hot_genres
    added = [c for c in state.candidates if c.origin == "REFRESH"]
    assert all(catalog.movie_genres[catalog.movie_index[c.movie_id], 5] for c in added)
    assert not (set(result.added) & before_ids)
    for group in (UNEXPLORED, DISTANT):
        initial = state.initial_group_counts.get(group, 0)
        assert sum(c.group == group for c in state.candidates) >= int(np.ceil(initial * 0.5))


def test_session_score_sign_and_time_decay():
    cfg = RecommenderConfig()
    neighbours = {10: (np.array([1, 2]), np.array([0.8, 0.4]), np.array([False, False])),
                  20: (np.array([3]), np.array([0.9]), np.array([False]))}
    events = [SessionEvent(10, 1.0, T0), SessionEvent(20, -1.0, T0 - timedelta(hours=2))]
    scores, best, sim = session_scores(np.array([1, 2, 3, 4]), events, neighbours, T0, cfg.session,
                                       cfg.similarity)
    assert scores[0] > scores[1] > 0 > scores[2]
    assert scores[3] == 0
    assert best[0] == 0 and sim[0] == pytest.approx(0.8)
    # The disliked movie was two hours ago: its weight decayed (half-life 30 min).
    assert abs(scores[2]) < 0.1


def test_adaptive_weights_formula_and_floor():
    assert adaptive_weights(0, 0.1, 0.3) == (1.0, 0.0)
    alpha, beta = adaptive_weights(10, 0.1, 0.3)
    assert alpha == pytest.approx(0.5) and beta == pytest.approx(0.5)
    assert adaptive_weights(100, 0.1, 0.3)[0] == 0.3


# ----------------------------------------------------------- ranking
def _candidates(catalog):
    pref = [RankCandidate(int(m), PREFERENCE, None, 5.0 - i * 0.05, 0) for i, m in enumerate(catalog.movie_ids[:30])]
    explo = [RankCandidate(int(m), EXPLORATION, UNEXPLORED, 3.0, 0.5) for m in catalog.movie_ids[30:40]]
    return pref, explo


def test_rank_variants_exclusion_and_slots():
    catalog = make_catalog()
    cfg = RecommenderConfig()
    profile = profile_with(catalog, interested=[0])
    pref, explo = _candidates(catalog)
    excluded = {int(catalog.movie_ids[0])}
    common = dict(catalog=catalog, profile=profile, session=None, neighbours={}, excluded_ids=excluded,
                  as_of=T0, cfg=cfg)
    m1 = rank(pref + explo, variant=Variant.M1, **common)
    assert all(it.pool_type == PREFERENCE for it in m1.items)
    assert len(m1.items) == 10 and int(catalog.movie_ids[0]) not in {it.movie_id for it in m1.items}
    assert m1.gamma == 0.0
    m2 = rank(pref + explo, variant=Variant.M2, **common)
    assert sum(it.pool_type == EXPLORATION for it in m2.items) >= cfg.ranking.exploration_slots
    assert [it.rank for it in m2.items] == list(range(1, 11))
    assert all(m2.items[i].score >= m2.items[i + 1].score for i in range(9))


def test_m4_uses_session_and_explains():
    catalog = make_catalog()
    cfg = RecommenderConfig()
    profile = profile_with(catalog, interested=[0])
    pref, explo = _candidates(catalog)
    # Mid CF score (S_P ~ 0.62) but strongly similar to every movie of an 8-event session:
    # beta = 1 - 1/(1 + 0.1 * 8) ~ 0.44 lifts it above the top CF movies.
    target = pref[15].movie_id
    state = SessionState.new(catalog.n_genres)
    for k in range(8):
        apply_event(state, catalog.genre_mask_of(100 + k), SessionEvent(100 + k, 1.0, T0), cfg.session)
    neighbours = {100 + k: (np.array([target]), np.array([0.9]), np.array([False])) for k in range(8)}
    common = dict(catalog=catalog, profile=profile, session=state, neighbours=neighbours,
                  excluded_ids=set(), as_of=T0, cfg=cfg)
    m3 = rank(pref + explo, variant=Variant.M3, **common)
    m4 = rank(pref + explo, variant=Variant.M4, **common)
    assert m3.beta == 0.0 and m4.beta > 0
    assert target not in {it.movie_id for it in m3.items}
    hit = next(it for it in m4.items if it.movie_id == target)
    assert hit.reason["type"] == "SIMILAR_TO_SESSION"


def test_new_movie_slot():
    catalog = make_catalog(extra_new=1)
    cfg = RecommenderConfig()
    profile = profile_with(catalog, interested=[0])
    pref, explo = _candidates(catalog)
    new_id = int(catalog.movie_ids[-1])
    candidates = pref + explo + [RankCandidate(new_id, NEW, None, 3.2, 0)]
    common = dict(catalog=catalog, profile=profile, session=None, neighbours={}, excluded_ids=set(),
                  as_of=T0, variant=Variant.M2)
    # Only the reserved new-movie slot can bring the (low CF score) new movie into the Top-10.
    on = rank(candidates, cfg=cfg.with_overrides({"ranking.exploration_slots": 0}), **common)
    item = next(it for it in on.items if it.movie_id == new_id)
    assert item.reason["type"] == "NEW_MOVIE"
    off = rank(candidates, cfg=cfg.with_overrides({"ranking.exploration_slots": 0,
                                                   "ranking.new_movie_slots": 0}), **common)
    assert new_id not in {it.movie_id for it in off.items}


# ----------------------------------------------------------- metrics
def test_ranking_metrics():
    assert M.recall_at_k([1, 2, 3], {2, 9}, 10) == 0.5
    assert M.ndcg_at_k([2, 1], {2}, 10) == 1.0
    assert M.ndcg_at_k([1, 2], {2}, 10) == pytest.approx(1 / np.log2(3))
    assert M.hit_rate([1], {2}, 10) == 0.0
    same = np.array([[1, 0], [1, 0]], bool)
    assert M.intra_list_diversity(same) == 0.0
    assert M.intra_list_diversity(np.array([[1, 0], [0, 1]], bool)) == 1.0
    assert M.catalog_coverage([[1, 2], [2, 3]], 10) == 0.3
    assert M.personalization([[1, 2], [1, 2]]) == 0.0
    assert M.personalization([[1, 2], [3, 4]]) == 1.0


def test_unknown_status_constant():
    assert UNKNOWN == 0
