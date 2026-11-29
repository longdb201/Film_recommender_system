"""Queries that serve the online recommendation flow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.models.recommendation import CandidateGeneration


@dataclass
class VisibleInteraction:
    interaction_id: int
    movie_id: int
    event_type: str
    rating: float | None
    occurred_at: datetime
    source: str


@dataclass
class CandidateRow:
    movie_id: int
    pool_type: str
    exploration_group: str | None
    base_score: float
    cf_score: float
    initial_rank: int


VISIBLE_SQL = """
    SELECT i.interaction_id, i.movie_id, i.event_type, i.rating::float8, i.occurred_at, i.source
    FROM core.interactions i
    WHERE i.user_id = :u
      AND (i.source <> 'MOVIELENS' OR EXISTS (
            SELECT 1 FROM ml.dataset_interactions di
            WHERE di.dataset_id = :d AND di.interaction_id = i.interaction_id
              AND di.split_type IN ('TRAIN', 'VALIDATION')))
    ORDER BY i.occurred_at, i.interaction_id
"""


class RecommendationRepository:
    def __init__(self, db: Session):
        self.db = db

    # ---------------------------------------------------------------- history
    def visible_interactions(self, user_id: int, dataset_id: int) -> list[VisibleInteraction]:
        rows = self.db.execute(text(VISIBLE_SQL), {"u": user_id, "d": dataset_id}).all()
        return [VisibleInteraction(*row) for row in rows]

    def onboarding_genres(self, user_id: int) -> list[int]:
        return list(self.db.execute(
            text("SELECT genre_id FROM app.user_genre_preferences WHERE user_id = :u ORDER BY genre_id"),
            {"u": user_id},
        ).scalars())

    def set_onboarding_genres(self, user_id: int, genre_ids: list[int]) -> None:
        self.db.execute(text("DELETE FROM app.user_genre_preferences WHERE user_id = :u"), {"u": user_id})
        for genre_id in sorted(set(genre_ids)):
            self.db.execute(
                text("INSERT INTO app.user_genre_preferences(user_id, genre_id) VALUES (:u, :g)"),
                {"u": user_id, "g": genre_id},
            )

    # ------------------------------------------------------------- generation
    def current_generation(self, pipeline_run_id: int, user_id: int) -> CandidateGeneration | None:
        return self.db.scalar(
            select(CandidateGeneration)
            .where(CandidateGeneration.pipeline_run_id == pipeline_run_id,
                   CandidateGeneration.user_id == user_id)
            .order_by(CandidateGeneration.generation_id.desc())
            .limit(1)
        )

    def generation_candidates(self, generation_id: int) -> list[CandidateRow]:
        rows = self.db.execute(
            text(
                """
                SELECT movie_id, pool_type, exploration_group, base_score, cf_score, initial_rank
                FROM app.user_candidates WHERE generation_id = :g
                ORDER BY pool_type DESC, initial_rank
                """
            ),
            {"g": generation_id},
        ).all()
        return [CandidateRow(*row) for row in rows]

    def profile_rows(self, pipeline_run_id: int, user_id: int):
        return self.db.execute(
            text(
                """
                SELECT genre_id, raw_score, preference_score, interaction_count, confidence, status
                FROM app.user_genre_profiles WHERE pipeline_run_id = :p AND user_id = :u
                """
            ),
            {"p": pipeline_run_id, "u": user_id},
        ).all()

    # ----------------------------------------------------------- similarities
    def neighbours(self, pipeline_run_id: int, movie_ids: list[int]):
        """movie_id -> (neighbour ids, similarities, is_content flags).

        ITEM_CF edges are always used. CONTENT edges are added only when the
        source or the target movie has no latent factors (new movies), so
        cold-start movies still take part in the session score.
        """
        if not movie_ids:
            return {}
        rows = self.db.execute(
            text(
                """
                SELECT s.movie_id, s.similar_movie_id, s.similarity, s.similarity_type
                FROM app.movie_similarities s
                WHERE s.pipeline_run_id = :p AND s.movie_id = ANY(:ids)
                  AND (s.similarity_type = 'ITEM_CF'
                       OR NOT EXISTS (SELECT 1 FROM app.movie_quality_stats q
                                      WHERE q.pipeline_run_id = :p AND q.movie_id = s.similar_movie_id
                                        AND q.has_cf_factors)
                       OR NOT EXISTS (SELECT 1 FROM app.movie_quality_stats q
                                      WHERE q.pipeline_run_id = :p AND q.movie_id = s.movie_id
                                        AND q.has_cf_factors))
                """
            ),
            {"p": pipeline_run_id, "ids": list({int(m) for m in movie_ids})},
        ).all()
        return merge_neighbours(rows)

    def similar_movies(self, pipeline_run_id: int, movie_id: int, limit: int = 10):
        return self.db.execute(
            text(
                """
                SELECT s.similar_movie_id, s.similarity, s.similarity_type
                FROM app.movie_similarities s
                WHERE s.pipeline_run_id = :p AND s.movie_id = :m
                ORDER BY (s.similarity_type = 'ITEM_CF') DESC, s.rank
                LIMIT :n
                """
            ),
            {"p": pipeline_run_id, "m": movie_id, "n": limit},
        ).all()

    # ------------------------------------------------------------------ stats
    def visible_counts(self, user_id: int, dataset_id: int) -> tuple[int, int]:
        row = self.db.execute(
            text(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE event_type = 'RATING') FROM ({VISIBLE_SQL}) v"),
            {"u": user_id, "d": dataset_id},
        ).one()
        return int(row[0]), int(row[1])


def merge_neighbours(rows) -> dict:
    """Group (movie_id, other, similarity, type) rows; ITEM_CF wins over CONTENT."""
    grouped: dict[int, dict[int, tuple[float, bool]]] = {}
    for movie_id, other, sim, kind in rows:
        entry = grouped.setdefault(int(movie_id), {})
        is_content = kind == "CONTENT"
        current = entry.get(int(other))
        if current is None or (current[1] and not is_content):
            entry[int(other)] = (float(sim), is_content)
    return {
        movie_id: (
            np.array(list(pairs.keys()), dtype=np.int64),
            np.array([v[0] for v in pairs.values()], dtype=np.float64),
            np.array([v[1] for v in pairs.values()], dtype=bool),
        )
        for movie_id, pairs in grouped.items()
    }
