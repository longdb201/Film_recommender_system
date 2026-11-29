"""Write precomputed recommendation data (schema app) for a pipeline run."""

from __future__ import annotations

import io
from collections.abc import Iterable

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.recommendation.candidate_generation.generator import UserGeneration
from src.recommendation.catalog import Catalog
from src.recommendation.features import SimilarityEdges
from src.recommendation.profiles import STATUS_NAMES, GenreProfile


def copy_lines(db: Session, table: str, columns: tuple[str, ...], lines: Iterable[str], chunk: int = 200_000) -> int:
    """COPY pre-formatted CSV lines (no quoting needed for numeric data)."""
    cursor = db.connection().connection.cursor()
    sql = f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv, NULL '')"
    total, batch = 0, []
    for line in lines:
        batch.append(line)
        if len(batch) >= chunk:
            cursor.copy_expert(sql, io.StringIO("".join(batch)))
            total += len(batch)
            batch = []
    if batch:
        cursor.copy_expert(sql, io.StringIO("".join(batch)))
        total += len(batch)
    cursor.close()
    return total


def _num(value) -> str:
    if value is None:
        return ""
    value = float(value)
    return "" if value != value else f"{value:.6g}"


def write_quality(db: Session, pipeline_run_id: int, catalog: Catalog, rating_mean_known: np.ndarray) -> int:
    def rows():
        for i, movie_id in enumerate(catalog.movie_ids):
            yield (
                f"{pipeline_run_id},{movie_id},{int(catalog.rating_count[i])},"
                f"{_num(rating_mean_known[i])},{_num(catalog.quality[i])},"
                f"{_num(catalog.popularity[i])},{_num(catalog.novelty[i])},"
                f"{_num(catalog.cf_baseline[i])},{'t' if catalog.has_cf[i] else 'f'},"
                f"{'t' if catalog.eligible[i] else 'f'}\n"
            )
    return copy_lines(
        db, "app.movie_quality_stats",
        ("pipeline_run_id", "movie_id", "rating_count", "rating_mean", "bayesian_score",
         "popularity", "novelty", "cf_baseline", "has_cf_factors", "is_eligible"),
        rows(),
    )


def write_genre_tables(db: Session, pipeline_run_id: int, catalog: Catalog, genre_stats: dict) -> None:
    lines = []
    for g, genre_id in enumerate(catalog.genre_ids):
        lines.append(
            f"{pipeline_run_id},{genre_id},{int(genre_stats['movie_count'][g])},"
            f"{int(genre_stats['rating_count'][g])},{_num(genre_stats['mean_rating'][g])},"
            f"{_num(genre_stats['baseline_preference'][g])}\n"
        )
    copy_lines(db, "app.genre_stats",
               ("pipeline_run_id", "genre_id", "movie_count", "rating_count", "mean_rating",
                "baseline_preference"), lines)
    sims = []
    for a, genre_a in enumerate(catalog.genre_ids):
        for b, genre_b in enumerate(catalog.genre_ids):
            if a != b:
                sims.append(f"{pipeline_run_id},{genre_a},{genre_b},{_num(catalog.genre_jaccard[a, b])},JACCARD\n")
    copy_lines(db, "app.genre_similarities",
               ("pipeline_run_id", "genre_id", "similar_genre_id", "similarity", "similarity_type"), sims)


def write_similarities(db: Session, pipeline_run_id: int, catalog: Catalog, edges: SimilarityEdges, kind: str) -> int:
    ids = catalog.movie_ids

    def rows():
        for s, t, sim, r in zip(edges.source, edges.target, edges.similarity, edges.rank):
            yield f"{pipeline_run_id},{ids[s]},{ids[t]},{kind},{float(sim):.5f},{int(r)}\n"
    return copy_lines(db, "app.movie_similarities",
                      ("pipeline_run_id", "movie_id", "similar_movie_id", "similarity_type",
                       "similarity", "rank"), rows())


def _profile_lines(pipeline_run_id: int, user_id: int, genre_ids, raw, smoothed, counts, conf, status):
    for g, genre_id in enumerate(genre_ids):
        yield (
            f"{pipeline_run_id},{user_id},{genre_id},{_num(raw[g])},{_num(smoothed[g])},"
            f"{int(counts[g])},{_num(conf[g])},{STATUS_NAMES[int(status[g])]}\n"
        )


PROFILE_COLUMNS = ("pipeline_run_id", "user_id", "genre_id", "raw_score", "preference_score",
                   "interaction_count", "confidence", "status")


def write_profiles_bulk(db: Session, pipeline_run_id: int, user_ids: np.ndarray, genre_ids, raw, smoothed,
                        counts, conf, status) -> int:
    def rows():
        for u, user_id in enumerate(user_ids):
            yield from _profile_lines(pipeline_run_id, int(user_id), genre_ids, raw[u], smoothed[u],
                                      counts[u], conf[u], status[u])
    return copy_lines(db, "app.user_genre_profiles", PROFILE_COLUMNS, rows())


def write_profile(db: Session, pipeline_run_id: int, user_id: int, genre_ids, profile: GenreProfile) -> None:
    db.execute(
        text("DELETE FROM app.user_genre_profiles WHERE pipeline_run_id = :p AND user_id = :u"),
        {"p": pipeline_run_id, "u": user_id},
    )
    copy_lines(db, "app.user_genre_profiles", PROFILE_COLUMNS, list(_profile_lines(
        pipeline_run_id, user_id, genre_ids, profile.raw, profile.smoothed, profile.counts,
        profile.confidence, profile.status)))


GENERATION_COLUMNS = ("generation_id", "pipeline_run_id", "user_id", "strategy", "trigger_type",
                      "visible_interaction_count", "rating_count", "preference_count",
                      "exploration_count", "user_bias", "user_factors")
CANDIDATE_COLUMNS = ("generation_id", "user_id", "movie_id", "pool_type", "exploration_group",
                     "base_score", "cf_score", "initial_rank")


def reserve_generation_ids(db: Session, count: int) -> list[int]:
    if count <= 0:
        return []
    return list(db.execute(
        text("SELECT nextval(pg_get_serial_sequence('app.candidate_generations', 'generation_id')) "
             "FROM generate_series(1, :n)"),
        {"n": count},
    ).scalars())


def _generation_line(generation_id, pipeline_run_id, user_id, gen: UserGeneration, trigger, visible, ratings):
    if gen.user_factors is None:
        factors = ""
    else:
        factors = '"{' + ",".join(f"{v:.6g}" for v in gen.user_factors) + '}"'
    return (
        f"{generation_id},{pipeline_run_id},{user_id},{gen.strategy},{trigger},{visible},{ratings},"
        f"{len(gen.preference)},{len(gen.exploration)},{_num(gen.user_bias)},{factors}\n"
    )


def _candidate_lines(generation_id, user_id, gen: UserGeneration, movie_ids):
    for rank, (pos, base, cf) in enumerate(
        zip(gen.preference.positions, gen.preference.base_scores, gen.preference_cf), start=1
    ):
        yield f"{generation_id},{user_id},{movie_ids[pos]},PREFERENCE,,{base:.5f},{cf:.5f},{rank}\n"
    for rank, (pos, base, cf, group) in enumerate(
        zip(gen.exploration.positions, gen.exploration.base_scores, gen.exploration_cf,
            gen.exploration.groups), start=1
    ):
        yield f"{generation_id},{user_id},{movie_ids[pos]},EXPLORATION,{group},{base:.5f},{cf:.5f},{rank}\n"


def write_generations(
    db: Session,
    pipeline_run_id: int,
    catalog: Catalog,
    items: list[tuple[int, UserGeneration, int, int]],
    trigger: str,
) -> list[int]:
    """items: (user_id, generation, visible_interaction_count, rating_count)."""
    ids = reserve_generation_ids(db, len(items))
    copy_lines(db, "app.candidate_generations", GENERATION_COLUMNS, (
        _generation_line(gid, pipeline_run_id, uid, gen, trigger, vis, rat)
        for gid, (uid, gen, vis, rat) in zip(ids, items)
    ))

    def candidate_rows():
        for gid, (uid, gen, _, _) in zip(ids, items):
            yield from _candidate_lines(gid, uid, gen, catalog.movie_ids)
    copy_lines(db, "app.user_candidates", CANDIDATE_COLUMNS, candidate_rows())
    return ids


def prune_generations(db: Session, pipeline_run_id: int, user_id: int, keep: int) -> int:
    """Delete old generations of a user, keeping the newest ``keep``."""
    result = db.execute(
        text(
            """
            DELETE FROM app.candidate_generations
            WHERE generation_id IN (
                SELECT generation_id FROM app.candidate_generations
                WHERE pipeline_run_id = :p AND user_id = :u
                ORDER BY generation_id DESC OFFSET :keep
            )
            """
        ),
        {"p": pipeline_run_id, "u": user_id, "keep": keep},
    )
    return result.rowcount or 0
