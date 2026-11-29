"""Offline evaluation protocol shared by the TEST evaluation and the parameter study.

A protocol is a list of ``UserCase`` objects: what the system knows about a
user (history), the chronological sequence that follows (session context, then
targets) and how the user is served (trained vector, fold-in vector or cold
start). ``evaluate`` replays every case with the production code paths
(build_generation, apply_event, should_refresh/refresh_exploration, rank) and
returns *per-case* metric arrays, so two configurations evaluated on the same
cases can be compared pairwise (``paired_difference``).

Per case:
  * c = min(context_size, |sequence| // 2) context events (or ``case.context``);
  * relevant items = later sequence movies rated >= 4 (optionally only the next
    ``case.window`` events); cases without relevant items are skipped;
  * context movies are excluded from every list (they were just consumed).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from src.recommendation.candidate_generation.generator import CF, COLD_START, CFScorer, UserGeneration, build_generation
from src.recommendation.candidate_generation.scoring import topic_scores
from src.recommendation.catalog import Catalog
from src.recommendation.collaborative_filtering.mf import MFModel
from src.recommendation.config import RecommenderConfig, SignalConfig, Variant
from src.recommendation.data.loaders import EVENT_CODES, EVENT_NAMES
from src.recommendation.evaluation import metrics as M
from src.recommendation.profiles import GenreProfile, compute_profile
from src.recommendation.ranking.ranker import EXPLORATION, NEW, PREFERENCE, RankCandidate, new_movie_candidates, rank
from src.recommendation.session.refresh import mark_refreshed, refresh_exploration, should_refresh
from src.recommendation.session.state import SessionCandidateRow, SessionEvent, SessionState, apply_event
from src.recommendation.signals import EXCLUDING_EVENTS, session_signal

RATING = EVENT_CODES["RATING"]
EXCLUDING_CODES = np.array(sorted(EVENT_CODES[e] for e in EXCLUDING_EVENTS), dtype=np.int8)
VARIANTS = (Variant.M1, Variant.M2, Variant.M3, Variant.M4)
RELEVANT_RATING = 4.0
TOP_K = 10


@dataclass
class UserCase:
    user_id: int
    h_movies: np.ndarray            # history (what the snapshot knows), any order
    h_events: np.ndarray            # EVENT_CODES
    h_ratings: np.ndarray           # NaN for non-rating events
    s_movies: np.ndarray            # chronological sequence: context, then targets
    s_ratings: np.ndarray
    s_times: np.ndarray             # epoch seconds
    segment: str                    # history-size segment label
    cold: bool = False              # COLD_START generation (no user vector)
    s_events: np.ndarray | None = None   # event types of the sequence (default RATING)
    context: int | None = None      # explicit number of context events
    window: int | None = None       # targets limited to the next ``window`` events
    vector: tuple[float, np.ndarray] | None = None   # explicit (b_u, p_u), e.g. fold-in
    onboarding: np.ndarray | None = None              # declared genres (bool per genre)
    extra_excluded: np.ndarray | None = None          # consumed movies not yet in the long-term state


@dataclass
class EvalWorld:
    """Everything a protocol needs in memory (picklable)."""

    catalog: Catalog
    model: MFModel | None
    neighbours: dict
    cases: list[UserCase]
    include_new_items: bool = False   # inject NEW candidates (item cold-start studies)
    meta: dict = field(default_factory=dict)


@dataclass
class EvalResult:
    case_index: list[int] = field(default_factory=list)
    segments: list[str] = field(default_factory=list)
    session_segments: list[str] = field(default_factory=list)
    refreshes: list[int] = field(default_factory=list)
    values: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(list)))
    lists: dict = field(default_factory=lambda: defaultdict(list))
    latency_ms: dict = field(default_factory=lambda: defaultdict(list))

    def array(self, variant: str, metric: str) -> np.ndarray:
        return np.asarray(self.values[variant][metric], dtype=np.float64)

    def compact(self) -> "EvalResult":
        """Plain dicts/arrays (picklable, smaller) for transfer between processes."""
        out = EvalResult(list(self.case_index), list(self.segments), list(self.session_segments),
                         list(self.refreshes))
        out.values = {v: {m: np.asarray(x, dtype=np.float32) for m, x in d.items()} for v, d in self.values.items()}
        out.lists = {v: list(x) for v, x in self.lists.items()}
        out.latency_ms = {v: list(x) for v, x in self.latency_ms.items()}
        return out


# --------------------------------------------------------------------- signals
def long_term_values(events: np.ndarray, ratings: np.ndarray, sig: SignalConfig) -> np.ndarray:
    """Vectorised ``signals.long_term_signal`` (f) for arrays of events."""
    events = np.asarray(events)
    out = np.zeros(events.size)
    is_rating = events == RATING
    out[is_rating] = np.clip((np.asarray(ratings, dtype=np.float64)[is_rating] - 3.0) / 2.0, -1.0, 1.0)
    out[events == EVENT_CODES["LIKE"]] = sig.like_signal
    out[events == EVENT_CODES["DISLIKE"]] = sig.dislike_signal
    out[events == EVENT_CODES["VIEW"]] = sig.view_long_term
    out[events == EVENT_CODES["CLICK"]] = sig.click_long_term
    return out


def _session_value(event: int, rating: float, sig: SignalConfig) -> float:
    name = EVENT_NAMES[int(event)]
    return session_signal(name, float(rating) if name == "RATING" else None, sig)


def case_profile(case: UserCase, catalog: Catalog, cfg: RecommenderConfig) -> GenreProfile:
    pos = catalog.positions(case.h_movies) if case.h_movies.size else np.zeros(0, dtype=np.int64)
    ok = pos >= 0
    rows = catalog.movie_genres[pos[ok]] if ok.any() else np.zeros((0, catalog.n_genres), dtype=bool)
    signals = long_term_values(case.h_events, case.h_ratings, cfg.signals)[ok] if ok.any() else np.zeros(0)
    return compute_profile(rows, signals, catalog.genre_baseline, cfg.profile, case.onboarding)


def case_targets(case: UserCase, context_size: int) -> tuple[int, set[int]]:
    """(number of context events, relevant movie ids) of a case (config independent)."""
    n = len(case.s_movies)
    c = case.context if case.context is not None else min(context_size, n // 2)
    end = n if case.window is None else min(n, c + case.window)
    targets = {int(m) for m, r in zip(case.s_movies[c:end], case.s_ratings[c:end]) if r >= RELEVANT_RATING}
    return c, targets


# ------------------------------------------------------------------ evaluation
@dataclass
class _Prepared:
    profile: GenreProfile
    excluded_ids: set[int]
    generation: UserGeneration


def prepare_generation(world: EvalWorld, case: UserCase, cfg: RecommenderConfig) -> _Prepared:
    catalog, model = world.catalog, world.model
    profile = case_profile(case, catalog, cfg)
    excluded_ids = {int(m) for m, e in zip(case.h_movies, case.h_events) if e in EXCLUDING_CODES}
    excluded_mask = catalog.mask_of(excluded_ids)
    if case.cold:
        generation = build_generation(catalog=catalog, model=model, profile=profile, excluded=excluded_mask,
                                      cfg=cfg, strategy=COLD_START, onboarding=case.onboarding)
    else:
        vector = case.vector if case.vector is not None else (model.user_vector(case.user_id) if model else None)
        if vector is None:
            generation = build_generation(catalog=catalog, model=model, profile=profile, excluded=excluded_mask,
                                          cfg=cfg, strategy=COLD_START, onboarding=case.onboarding)
        else:
            generation = build_generation(catalog=catalog, model=model, profile=profile, excluded=excluded_mask,
                                          cfg=cfg, strategy=CF, user_bias=vector[0], user_factors=vector[1])
    return _Prepared(profile, excluded_ids, generation)


def evaluate(
    world: EvalWorld,
    cfg: RecommenderConfig,
    *,
    variants: tuple[Variant, ...] = VARIANTS,
    case_ids: list[int] | None = None,
    context_size: int = 5,
    generation_cache: dict | None = None,
    split_sessions: bool = False,
    log=None,
    log_every: int = 250,
) -> EvalResult:
    """Replay the cases with ``cfg``; returns per-case metrics for every variant.

    generation_cache: optional dict case index -> prepared generation, filled on
    the first call and reused when only session/ranking parameters change.
    split_sessions: restart the session when two context events are further apart
    than ``session.timeout_minutes`` (as online); off by default so the TEST
    protocol stays comparable with earlier reports.
    """
    catalog = world.catalog
    result = EvalResult()
    started = time.perf_counter()
    indices = range(len(world.cases)) if case_ids is None else case_ids
    for done, idx in enumerate(indices, start=1):
        case = world.cases[idx]
        c, targets = case_targets(case, context_size)
        if not targets:
            continue
        prepared = generation_cache.get(idx) if generation_cache is not None else None
        if prepared is None:
            prepared = prepare_generation(world, case, cfg)
            if generation_cache is not None:
                generation_cache[idx] = prepared
        profile, excluded_ids, gen = prepared.profile, prepared.excluded_ids, prepared.generation

        pref = [RankCandidate(int(catalog.movie_ids[p]), PREFERENCE, None, float(cf), float(b))
                for p, cf, b in zip(gen.preference.positions, gen.preference_cf, gen.preference.base_scores)]

        def initial_rows() -> list[SessionCandidateRow]:
            return [SessionCandidateRow(int(catalog.movie_ids[p]), g, "INITIAL", float(b), float(cf), float(b))
                    for p, cf, b, g in zip(gen.exploration.positions, gen.exploration_cf,
                                           gen.exploration.base_scores, gen.exploration.groups)]

        explo_rows = initial_rows()

        # Session replay of the context events (same code as the online service).
        events = case.s_events if case.s_events is not None else np.full(len(case.s_movies), RATING, dtype=np.int8)
        context = list(zip(case.s_movies[:c], case.s_ratings[:c], case.s_times[:c], events[:c]))
        state = SessionState.new(catalog.n_genres)
        state.seed_candidates(explo_rows)
        context_ids = {int(m) for m, _, _, _ in context}
        if case.extra_excluded is not None:
            # Online, the visible interactions at request time are excluded even when the
            # generation (pools, profile) predates them.
            context_ids |= {int(m) for m in case.extra_excluded}
        pref_ids = {cand.movie_id for cand in pref}
        refreshed = 0
        scorer = None
        previous_ts = None
        timeout_s = cfg.session.timeout_minutes * 60.0
        for movie_id, rating, ts, event in context:
            if split_sessions and previous_ts is not None and int(ts) - previous_ts > timeout_s:
                # Gap longer than the timeout: the online service expires the session and opens a
                # new one seeded with the generation's Exploration Pool.
                state = SessionState.new(catalog.n_genres)
                state.seed_candidates(initial_rows())
            previous_ts = int(ts)
            at = datetime.fromtimestamp(int(ts), timezone.utc)
            signal = _session_value(event, rating, cfg.signals)
            apply_event(state, catalog.genre_mask_of(int(movie_id)), SessionEvent(int(movie_id), signal, at), cfg.session)
            if should_refresh(state, cfg).triggered:
                if scorer is None:
                    scorer = CFScorer(catalog, world.model, gen.user_bias, gen.user_factors)
                excl = catalog.mask_of(excluded_ids | pref_ids | context_ids)
                refresh_exploration(state, profile, catalog, excl, scorer, cfg)
                mark_refreshed(state)
                refreshed += 1
        as_of = (datetime.fromtimestamp(int(context[-1][2]), timezone.utc) if context
                 else datetime.fromtimestamp(int(case.s_times[0]), timezone.utc))
        rank_excluded = excluded_ids | context_ids
        explo_initial = [RankCandidate(r.movie_id, EXPLORATION, r.group, r.cf_score, r.base_score) for r in explo_rows]
        explo_session = [RankCandidate(r.movie_id, EXPLORATION, r.group, r.cf_score, r.base_score)
                         for r in state.candidates]
        new_items: dict[bool, list[RankCandidate]] = {False: [], True: []}
        if world.include_new_items:
            if scorer is None:
                scorer = CFScorer(catalog, world.model, gen.user_bias, gen.user_factors)
            for use_session in (False, True):
                topic = topic_scores(profile.smoothed, state.genre_scores if use_session else None,
                                     cfg.session.eta_long_term)
                new_pos = new_movie_candidates(catalog, catalog.mask_of(rank_excluded), topic,
                                               cfg.ranking.new_movie_candidates)
                new_items[use_session] = [RankCandidate(int(catalog.movie_ids[p]), NEW, None, float(s), 0.0)
                                          for p, s in zip(new_pos, scorer(new_pos))]
        session_segment = "context_refreshed" if refreshed else ("context_no_refresh" if context else "no_context")
        cand_initial = pref_ids | {cand.movie_id for cand in explo_initial}
        cand_session = pref_ids | {cand.movie_id for cand in explo_session}

        result.case_index.append(idx)
        result.segments.append(case.segment)
        result.session_segments.append(session_segment)
        result.refreshes.append(refreshed)
        for variant in variants:
            use_session = variant.use_session_update
            candidates = pref + (explo_session if use_session else explo_initial)
            if variant.use_exploration:
                candidates = candidates + new_items[use_session]
            t0 = time.perf_counter()
            ranking = rank(candidates, catalog=catalog, profile=profile, session=state if use_session else None,
                           neighbours=world.neighbours, excluded_ids=rank_excluded, as_of=as_of, variant=variant,
                           cfg=cfg, cold_start=gen.strategy == COLD_START)
            result.latency_ms[variant.value].append((time.perf_counter() - t0) * 1000)
            top = [it.movie_id for it in ranking.items]
            positions = catalog.positions(top)
            positions = positions[positions >= 0]
            n_top = max(len(top), 1)
            explo = [it for it in ranking.items if it.pool_type != PREFERENCE]
            news = [it for it in ranking.items if it.pool_type == NEW]
            if variant.use_exploration:
                pool_ids = cand_session if use_session else cand_initial
                pool_ids = pool_ids | {cand.movie_id for cand in new_items[use_session]}
            else:
                pool_ids = pref_ids
            values = {
                "recall_at_10": M.recall_at_k(top, targets, TOP_K),
                "ndcg_at_10": M.ndcg_at_k(top, targets, TOP_K),
                "hit_rate_at_10": M.hit_rate(top, targets, TOP_K),
                "intra_list_diversity": M.intra_list_diversity(catalog.movie_genres[positions]),
                "novelty": M.mean_novelty(catalog.novelty[positions]),
                "exploration_share": len(explo) / n_top,
                "exploration_hits": sum(1 for it in explo if it.movie_id in targets),
                "candidate_recall": len(targets & pool_ids) / len(targets),
                "new_item_share": len(news) / n_top,
                "new_item_hits": sum(1 for it in news if it.movie_id in targets),
            }
            bucket = result.values[variant.value]
            for name, value in values.items():
                bucket[name].append(value)
            result.lists[variant.value].append(top)
        if log and done % log_every == 0:
            log(f"  evaluated {done}/{len(indices)} cases ({time.perf_counter() - started:.0f}s)")
    return result


# -------------------------------------------------------------------- summary
def summarize(result: EvalResult, catalog_size: int, *, segments: bool = True) -> dict:
    """Macro averages per ``variant``, ``variant|segment`` and ``variant|session_segment``."""
    out: dict[str, dict] = {}
    for variant, metrics in result.values.items():
        keys = {variant: np.ones(len(result.case_index), dtype=bool)}
        if segments:
            seg = np.asarray(result.segments)
            sseg = np.asarray(result.session_segments)
            for name in sorted(set(result.segments)):
                keys[f"{variant}|{name}"] = seg == name
            for name in sorted(set(result.session_segments)):
                keys[f"{variant}|{name}"] = sseg == name
        lists = result.lists.get(variant, [])
        for key, mask in keys.items():
            if not mask.any():
                continue
            entry = {name: round(float(np.mean(np.asarray(vals, dtype=np.float64)[mask])), 5)
                     for name, vals in metrics.items()}
            entry["users"] = int(mask.sum())
            chosen = [lst for lst, keep in zip(lists, mask) if keep]
            entry["catalog_coverage"] = round(M.catalog_coverage(chosen, catalog_size), 5)
            entry["personalization"] = round(M.personalization(chosen), 5)
            out[key] = entry
        latency = result.latency_ms.get(variant)
        if latency:
            out[variant]["rank_latency_ms_mean"] = round(float(np.mean(latency)), 3)
            out[variant]["rank_latency_ms_p95"] = round(float(np.percentile(latency, 95)), 3)
    return out


def paired_difference(a: EvalResult, b: EvalResult, variant: str, metric: str, z: float = 1.96) -> dict:
    """Mean of metric_b - metric_a over the cases evaluated by both, with a normal 95% CI."""
    ia = {idx: k for k, idx in enumerate(a.case_index)}
    pairs = [(ia[idx], k) for k, idx in enumerate(b.case_index) if idx in ia]
    if not pairs:
        return {"n": 0, "mean": 0.0, "low": 0.0, "high": 0.0, "significant": False}
    xa = a.array(variant, metric)[[p[0] for p in pairs]]
    xb = b.array(variant, metric)[[p[1] for p in pairs]]
    diff = xb - xa
    n = diff.size
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    low, high = mean - z * se, mean + z * se
    return {"n": int(n), "mean": mean, "low": low, "high": high,
            "significant": bool(low > 0 or high < 0)}


def mean_ci(values: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else 0.0
    return mean, mean - z * se, mean + z * se
