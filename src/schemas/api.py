"""Request/response models of the public API (section 9)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EventType = Literal["RATING", "VIEW", "CLICK", "LIKE", "DISLIKE"]
VariantName = Literal["M1", "M2", "M3", "M4"]


# ----------------------------------------------------------------- users
class UserProfileUpdate(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    gender: Literal["M", "F"] | None = None
    age_group: int | None = Field(default=None, ge=1, le=99)
    occupation_code: int | None = Field(default=None, ge=0, le=20)
    zip_code: str | None = Field(default=None, max_length=20)


class UserOut(BaseModel):
    user_id: int
    user_type: str
    display_name: str | None = None
    gender: str | None = None
    age_group: int | None = None
    occupation_code: int | None = None
    zip_code: str | None = None
    created_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class UserCreate(UserProfileUpdate):
    user_type: Literal["APP", "SIMULATOR"] = "APP"


class GenrePreferencesIn(BaseModel):
    genre_ids: list[int] = Field(default_factory=list, max_length=18)


class GenreOut(BaseModel):
    genre_id: int
    name: str

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------- movies
class MovieCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    release_year: int | None = Field(default=None, ge=1870, le=2100)
    genre_ids: list[int] = Field(min_length=1, max_length=10)
    source_movie_id: int | None = None


class MovieOut(BaseModel):
    movie_id: int
    title: str
    release_year: int | None = None
    genres: list[str] = Field(default_factory=list)
    rating_count: int | None = None
    rating_mean: float | None = None
    quality: float | None = None
    is_new: bool = False


class MovieList(BaseModel):
    items: list[MovieOut]
    total: int
    offset: int
    limit: int


# ----------------------------------------------------------- interactions
class InteractionIn(BaseModel):
    movie_id: int
    event_type: EventType = "RATING"
    rating: float | None = Field(default=None, ge=0.5, le=5.0)
    occurred_at: datetime | None = None
    idempotency_key: str | None = Field(default=None, max_length=80)


class InteractionBatchIn(BaseModel):
    items: list[InteractionIn] = Field(min_length=1, max_length=500)


class InteractionOut(BaseModel):
    interaction_id: int
    user_id: int | None = None
    movie_id: int
    event_type: str
    rating: float | None = None
    occurred_at: datetime
    source: str | None = None

    model_config = ConfigDict(from_attributes=True)


class InteractionResult(BaseModel):
    interaction_id: int
    movie_id: int
    event_type: str
    rating: float | None
    occurred_at: datetime
    duplicate: bool
    session_id: int | None
    attached: bool
    late: bool
    session_signal: float | None
    refresh: dict[str, Any] | None


class RecordResponse(BaseModel):
    items: list[InteractionResult]
    session_id: int | None
    session_version: int | None
    sessions_opened: int
    refreshes: int
    background_jobs: list[str]
    engine_ready: bool


# ------------------------------------------------------------------ admin
class SimulationCreate(BaseModel):
    scenario_type: Literal["BULK_INTERACTIONS", "NEW_USER", "EXISTING_USER_ADD_INTERACTION", "NEW_MOVIE"]
    requested_count: int | None = Field(default=None, ge=1, le=200_000)
    parameters: dict[str, Any] = Field(default_factory=dict)


class SimulationOut(BaseModel):
    simulation_run_id: int
    scenario_type: str
    status: str
    requested_count: int | None
    inserted_count: int
    parameters: dict[str, Any]
    result: dict[str, Any]
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ModelRunCreate(BaseModel):
    model_name: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    dataset_id: int | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class MetricsIn(BaseModel):
    metrics: dict[str, Any]
    complete: bool = False


class ModelRunOut(BaseModel):
    model_run_id: int
    model_name: str
    model_version: str
    dataset_id: int | None
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    status: str
    artifact_path: str | None = None
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class PipelineRunOut(BaseModel):
    pipeline_run_id: int
    dataset_id: int
    model_run_id: int | None
    pipeline_version: str
    status: str
    is_active: bool
    include_online_interactions: bool
    stats: dict[str, Any]
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    activated_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class PipelineCreate(BaseModel):
    dataset_id: int | None = None
    include_online: bool = True
    activate: bool = True
    overrides: dict[str, Any] = Field(default_factory=dict, description='e.g. {"ranking.gamma": 0.2}')


class EvaluationCreate(BaseModel):
    pipeline_run_id: int | None = None
    max_users: int | None = Field(default=None, ge=10)
    context_size: int = Field(default=5, ge=0, le=20)
    overrides: dict[str, Any] = Field(default_factory=dict)


class JobOut(BaseModel):
    job_id: int
    job_type: str
    status: str
    payload: dict[str, Any]
    result: dict[str, Any]
    attempts: int
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------- product features
URL_PATTERN = r"^https?://[^\s]+$"


class MovieMetadata(BaseModel):
    overview: str | None = Field(default=None, max_length=5000)
    poster_url: str | None = Field(default=None, max_length=500, pattern=URL_PATTERN)
    trailer_url: str | None = Field(default=None, max_length=500, pattern=URL_PATTERN)
    directors: list[str] | None = Field(default=None, max_length=10)
    cast: list[str] | None = Field(default=None, max_length=30)
    runtime_minutes: int | None = Field(default=None, ge=1, le=1000)
    country: str | None = Field(default=None, max_length=80)
    age_rating: str | None = Field(default=None, max_length=10)


class MovieCreateFull(MovieMetadata):
    title: str = Field(min_length=1, max_length=255)
    release_year: int | None = Field(default=None, ge=1870, le=2100)
    genre_ids: list[int] = Field(min_length=1, max_length=10)
    source_movie_id: int | None = None


class MovieUpdate(MovieMetadata):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    release_year: int | None = Field(default=None, ge=1870, le=2100)
    genre_ids: list[int] | None = Field(default=None, min_length=1, max_length=10)
    is_hidden: bool | None = None


class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    is_public: bool = False


class CollectionPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    is_public: bool | None = None


class CollectionItemIn(BaseModel):
    movie_id: int
    note: str | None = Field(default=None, max_length=300)


class ReviewIn(BaseModel):
    content: str = Field(min_length=1, max_length=5000)
    title: str | None = Field(default=None, max_length=150)
    rating: float | None = Field(default=None, ge=0.5, le=5.0)
    has_spoiler: bool = False


class ReportIn(BaseModel):
    reason: str = Field(default="Nội dung không phù hợp", min_length=1, max_length=200)


class ProfileIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    is_kids: bool = False
    avatar_color: str | None = Field(default=None, max_length=20)


class ProfilePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    is_kids: bool | None = None
    avatar_color: str | None = Field(default=None, max_length=20)


class NotificationsReadIn(BaseModel):
    ids: list[int] | None = None


class AccountPatch(BaseModel):
    role: Literal["USER", "ADMIN"] | None = None
    is_active: bool | None = None


class ModerationIn(BaseModel):
    status: Literal["VISIBLE", "HIDDEN"]
    note: str | None = Field(default=None, max_length=300)


class FeaturedIn(BaseModel):
    is_featured: bool
