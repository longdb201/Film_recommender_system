from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.dependencies.viewer import Viewer, get_optional_viewer, get_viewer
from src.core.database import get_db
from src.recommendation.config import Variant
from src.services.discovery_service import MOODS
from src.services.recommendation_service import RecommendationService

router = APIRouter()
sessions_router = APIRouter()


@router.get("")
def get_recommendations(
    viewer: Viewer = Depends(get_viewer),
    db: Session = Depends(get_db),
    limit: int = Query(10, ge=1, le=50),
    variant: Variant = Query(Variant.M4, description="M1 CF | M2 +Exploration | M3 +Session update | M4 +Adaptive"),
):
    """Top-N recommendations for the current profile in the current session."""
    return RecommendationService(db).recommend(viewer.user_id, top_n=limit, variant=variant, kids=viewer.is_kids,
                                               with_flags=True)


@router.get("/moods")
def list_moods():
    return [{"key": k, "label": v["label"], "description": v["description"], "genres": sorted(v["genres"])}
            for k, v in MOODS.items()]


@router.get("/mood/{mood}")
def mood_recommendations(mood: str, viewer: Viewer = Depends(get_viewer), db: Session = Depends(get_db),
                         limit: int = Query(12, ge=1, le=50)):
    """Context-aware list: genres of the chosen mood, ranked by the personal model."""
    try:
        return RecommendationService(db).recommend_mood(viewer.user_id, mood, kids=viewer.is_kids, top_n=limit)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown mood")


@router.get("/because")
def because_you_liked(viewer: Viewer = Depends(get_viewer), db: Session = Depends(get_db),
                      rows: int = Query(3, ge=1, le=6), per_row: int = Query(12, ge=4, le=24)):
    """Rows "because you liked X" built from item-based neighbours."""
    return RecommendationService(db).because_you_liked(viewer.user_id, kids=viewer.is_kids, rows=rows,
                                                       per_row=per_row)


@router.get("/surprise")
def surprise_me(viewer: Viewer = Depends(get_optional_viewer), db: Session = Depends(get_db)):
    """One random high-quality movie (personalised when logged in)."""
    try:
        return RecommendationService(db).surprise(viewer.user_id, kids=viewer.is_kids)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm được phim phù hợp")


@sessions_router.get("/current")
def current_session(viewer: Viewer = Depends(get_viewer), db: Session = Depends(get_db)):
    """Session state: genre interests (EMA), events and the session Exploration Pool."""
    overview = RecommendationService(db).session_overview(viewer.user_id)
    if overview is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No session yet")
    return overview


@sessions_router.post("/current/close")
def close_session(viewer: Viewer = Depends(get_viewer), db: Session = Depends(get_db)):
    return {"closed": RecommendationService(db).close_session(viewer.user_id)}
