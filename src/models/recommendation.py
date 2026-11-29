"""ORM models for schema ``app`` (data that directly serves recommendation)."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Integer,
    SmallInteger,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, REAL
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base

_PIPELINE_FK = "ml.pipeline_runs.pipeline_run_id"


# ---------------------------------------------------------------------------
# Catalog features (versioned by pipeline run)
# ---------------------------------------------------------------------------
class MovieQualityStat(Base):
    __tablename__ = "movie_quality_stats"
    __table_args__ = {"schema": "app"}

    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), primary_key=True
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    rating_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rating_mean: Mapped[float | None] = mapped_column(Float)
    bayesian_score: Mapped[float] = mapped_column(Float, nullable=False)
    popularity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    novelty: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    cf_baseline: Mapped[float | None] = mapped_column(Float)
    has_cf_factors: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class GenreStat(Base):
    __tablename__ = "genre_stats"
    __table_args__ = {"schema": "app"}

    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), primary_key=True
    )
    genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    movie_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rating_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mean_rating: Mapped[float | None] = mapped_column(Float)
    baseline_preference: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class GenreSimilarity(Base):
    __tablename__ = "genre_similarities"
    __table_args__ = {"schema": "app"}

    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), primary_key=True
    )
    genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    similar_genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    similarity: Mapped[float] = mapped_column(Float, nullable=False)
    similarity_type: Mapped[str] = mapped_column(String(20), nullable=False, default="JACCARD")


class MovieSimilarity(Base):
    __tablename__ = "movie_similarities"
    __table_args__ = {"schema": "app"}

    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), primary_key=True
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    similarity_type: Mapped[str] = mapped_column(String(20), primary_key=True)
    similar_movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    similarity: Mapped[float] = mapped_column(REAL, nullable=False)
    rank: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


# ---------------------------------------------------------------------------
# Long-term user state
# ---------------------------------------------------------------------------
class UserGenrePreference(Base):
    """Genres a user declared during onboarding (user input, not derived)."""

    __tablename__ = "user_genre_preferences"
    __table_args__ = {"schema": "app"}

    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), primary_key=True
    )
    genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class UserGenreProfile(Base):
    __tablename__ = "user_genre_profiles"
    __table_args__ = {"schema": "app"}

    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), primary_key=True
    )
    genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    raw_score: Mapped[float | None] = mapped_column(Float)
    preference_score: Mapped[float] = mapped_column(Float, nullable=False)
    interaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class CandidateGeneration(Base):
    """One materialisation of a user's Preference and Exploration pools."""

    __tablename__ = "candidate_generations"
    __table_args__ = {"schema": "app"}

    generation_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=False), primary_key=True
    )
    pipeline_run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    strategy: Mapped[str] = mapped_column(String(20), nullable=False)
    trigger_type: Mapped[str] = mapped_column(String(20), nullable=False)
    visible_interaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rating_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    preference_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    exploration_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    user_bias: Mapped[float | None] = mapped_column(REAL)
    user_factors: Mapped[list[float] | None] = mapped_column(ARRAY(REAL))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class UserCandidate(Base):
    __tablename__ = "user_candidates"
    __table_args__ = {"schema": "app"}

    generation_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("app.candidate_generations.generation_id", ondelete="CASCADE"),
        primary_key=True,
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    pool_type: Mapped[str] = mapped_column(String(12), nullable=False)
    exploration_group: Mapped[str | None] = mapped_column(String(12))
    base_score: Mapped[float] = mapped_column(REAL, nullable=False)
    cf_score: Mapped[float] = mapped_column(REAL, nullable=False)
    initial_rank: Mapped[int] = mapped_column(Integer, nullable=False)


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
class UserSession(Base):
    __tablename__ = "user_sessions"
    __table_args__ = {"schema": "app"}

    session_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=False), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    pipeline_run_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="SET NULL")
    )
    generation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("app.candidate_generations.generation_id", ondelete="SET NULL")
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="ACTIVE")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_interaction_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Optimistic concurrency token: every UPDATE checks and increments it.
    session_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    interaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    positive_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    positives_since_refresh: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    refresh_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_refresh_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )

    __mapper_args__ = {"version_id_col": session_version}


class SessionInteraction(Base):
    __tablename__ = "session_interactions"
    __table_args__ = {"schema": "app"}

    session_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.user_sessions.session_id", ondelete="CASCADE"), primary_key=True
    )
    sequence_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    interaction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("core.interactions.interaction_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    session_signal: Mapped[float] = mapped_column(REAL, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class SessionGenreState(Base):
    __tablename__ = "session_genre_states"
    __table_args__ = {"schema": "app"}

    session_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.user_sessions.session_id", ondelete="CASCADE"), primary_key=True
    )
    genre_id: Mapped[int] = mapped_column(
        SmallInteger, ForeignKey("core.genres.genre_id"), primary_key=True
    )
    interest_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    baseline_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    interaction_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_interaction_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class SessionCandidate(Base):
    __tablename__ = "session_candidates"
    __table_args__ = {"schema": "app"}

    session_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("app.user_sessions.session_id", ondelete="CASCADE"), primary_key=True
    )
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), primary_key=True
    )
    exploration_group: Mapped[str] = mapped_column(String(12), nullable=False)
    origin: Mapped[str] = mapped_column(String(12), nullable=False, default="INITIAL")
    base_score: Mapped[float] = mapped_column(REAL, nullable=False)
    cf_score: Mapped[float] = mapped_column(REAL, nullable=False)
    current_score: Mapped[float] = mapped_column(REAL, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    generation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("app.candidate_generations.generation_id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


# ---------------------------------------------------------------------------
# Recommendation log and background jobs
# ---------------------------------------------------------------------------
class RecommendationLog(Base):
    __tablename__ = "recommendation_logs"
    __table_args__ = {"schema": "app"}

    request_id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=False), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.users.user_id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("app.user_sessions.session_id", ondelete="SET NULL")
    )
    pipeline_run_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey(_PIPELINE_FK, ondelete="SET NULL")
    )
    generation_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("app.candidate_generations.generation_id", ondelete="SET NULL")
    )
    session_version: Mapped[int | None] = mapped_column(Integer)
    variant: Mapped[str] = mapped_column(String(10), nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )


class RecommendationLogItem(Base):
    __tablename__ = "recommendation_log_items"
    __table_args__ = {"schema": "app"}

    request_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("app.recommendation_logs.request_id", ondelete="CASCADE"),
        primary_key=True,
    )
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    movie_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("core.movies.movie_id", ondelete="CASCADE"), nullable=False
    )
    final_score: Mapped[float] = mapped_column(REAL, nullable=False)
    pool_type: Mapped[str] = mapped_column(String(12), nullable=False)
    exploration_group: Mapped[str | None] = mapped_column(String(12))
    components: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )


class BackgroundJob(Base):
    __tablename__ = "background_jobs"
    __table_args__ = {"schema": "app"}

    job_id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(40), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    dedup_key: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="PENDING")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    result: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb"), default=dict
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )
    locked_by: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("NOW()")
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


__all__ = [
    "MovieQualityStat",
    "GenreStat",
    "GenreSimilarity",
    "MovieSimilarity",
    "UserGenrePreference",
    "UserGenreProfile",
    "CandidateGeneration",
    "UserCandidate",
    "UserSession",
    "SessionInteraction",
    "SessionGenreState",
    "SessionCandidate",
    "RecommendationLog",
    "RecommendationLogItem",
    "BackgroundJob",
]

