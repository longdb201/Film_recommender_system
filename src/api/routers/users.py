from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.api.dependencies.auth import get_current_account, get_current_user, require_admin
from src.core.database import get_db
from src.models.account import Account
from src.models.genre import Genre
from src.models.user import User
from src.recommendation.profiles import STATUS_NAMES
from src.repositories.recommendation_repository import RecommendationRepository
from src.schemas.api import GenrePreferencesIn, UserCreate, UserOut, UserProfileUpdate
from src.services.engine_context import engine_cache
from src.services.user_service import UserService
from src.services.user_state_service import UserStateService
from src.services.user_stats_service import UserStatsService

router = APIRouter()


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.patch("/me", response_model=UserOut)
def update_me(
    request: UserProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    fields = request.model_dump(exclude_unset=True)
    return UserService(db).update_user(current_user.user_id, **fields)


@router.get("/me/genre-preferences")
def get_genre_preferences(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return {"genre_ids": RecommendationRepository(db).onboarding_genres(current_user.user_id)}


@router.put("/me/genre-preferences")
def set_genre_preferences(
    request: GenrePreferencesIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Onboarding: genres the user likes (used for cold start, never as dislikes)."""
    known = set(db.scalars(select(Genre.genre_id)))
    unknown = set(request.genre_ids) - known
    if unknown:
        raise HTTPException(422, f"Unknown genre ids: {sorted(unknown)}")
    repo = RecommendationRepository(db)
    repo.set_onboarding_genres(current_user.user_id, request.genre_ids)
    db.commit()
    ctx = engine_cache.get(db, required=False)
    regenerated = False
    if ctx is not None:
        generation = repo.current_generation(ctx.pipeline_run_id, current_user.user_id)
        if generation is None or generation.strategy == "COLD_START":
            UserStateService(db, ctx).build_generation(current_user.user_id, "ON_DEMAND")
            db.commit()
            regenerated = True
    return {"genre_ids": sorted(set(request.genre_ids)), "regenerated": regenerated}


@router.get("/me/profile")
def get_genre_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Long-term genre profile (P~, N, confidence, status) of the active snapshot."""
    ctx = engine_cache.get(db)
    users = UserStateService(db, ctx)
    profile = users.stored_profile(current_user.user_id)
    source = "STORED"
    if profile is None:
        repo = users.repo
        profile = users.compute_profile(
            repo.visible_interactions(current_user.user_id, ctx.dataset_id),
            repo.onboarding_genres(current_user.user_id),
        )
        source = "COMPUTED"
    catalog = ctx.catalog
    genres = [
        {
            "genre_id": int(catalog.genre_ids[g]),
            "genre": catalog.genre_names[g],
            "preference_score": round(float(profile.smoothed[g]), 4),
            "interaction_count": int(profile.counts[g]),
            "confidence": round(float(profile.confidence[g]), 4),
            "status": STATUS_NAMES[int(profile.status[g])],
        }
        for g in range(catalog.n_genres)
    ]
    genres.sort(key=lambda item: -item["preference_score"])
    return {"user_id": current_user.user_id, "pipeline_run_id": ctx.pipeline_run_id, "source": source,
            "genres": genres}


@router.get("/me/stats")
def my_statistics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    days: int = Query(30, ge=7, le=365),
):
    """Personal statistics (activity, ratings, genres, sessions, engagement with recommendations)."""
    return UserStatsService(db).overview(current_user.user_id, days)


@router.get("/me/interactions")
def my_interactions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    event_type: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
):
    rows = db.execute(
        text(
            """
            SELECT i.interaction_id, i.movie_id, m.title, m.release_year, i.event_type, i.rating::float8,
                   i.occurred_at, i.source
            FROM core.interactions i JOIN core.movies m ON m.movie_id = i.movie_id
            WHERE i.user_id = :u AND (CAST(:e AS varchar) IS NULL OR i.event_type = :e)
            ORDER BY i.occurred_at DESC, i.interaction_id DESC
            OFFSET :o LIMIT :l
            """
        ),
        {"u": current_user.user_id, "e": event_type, "o": offset, "l": limit},
    ).all()
    return {
        "items": [
            {"interaction_id": r[0], "movie_id": r[1], "title": r[2], "release_year": r[3],
             "event_type": r[4], "rating": r[5], "occurred_at": r[6], "source": r[7]}
            for r in rows
        ],
        "offset": offset,
        "limit": limit,
    }


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(request: UserCreate, _: Account = Depends(require_admin), db: Session = Depends(get_db)):
    """Create a user profile without login credentials (e.g. simulator users)."""
    return UserService(db).create_user(**request.model_dump())


@router.get("/{user_id}", response_model=UserOut)
def get_user(
    user_id: int,
    account: Account = Depends(get_current_account),
    db: Session = Depends(get_db),
):
    if account.role != "ADMIN" and account.user_id != user_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You can only view your own profile")
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    return user
