"""Reviews (spoiler tags, helpful votes, reports) and in-app notifications."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.dependencies.viewer import Viewer, get_optional_viewer, get_viewer
from src.core.database import get_db
from src.schemas.api import NotificationsReadIn, ReportIn, ReviewIn
from src.services.interaction_processing import InteractionInput, InteractionProcessor
from src.services.notification_service import NotificationService
from src.services.review_service import ReviewError, ReviewService

reviews_router = APIRouter()
notifications_router = APIRouter()


@reviews_router.get("/movies/{movie_id}/reviews")
def movie_reviews(movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_optional_viewer),
                  sort: str = Query("recent", pattern="^(recent|helpful)$"),
                  offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    return ReviewService(db).list_for_movie(movie_id, viewer.user_id, sort=sort, offset=offset, limit=limit)


@reviews_router.put("/movies/{movie_id}/review")
def upsert_review(movie_id: int, request: ReviewIn, db: Session = Depends(get_db),
                  viewer: Viewer = Depends(get_viewer)):
    """Write or edit my review; a star rating also becomes a RATING event for the recommender."""
    try:
        review, rating_changed = ReviewService(db).upsert(
            viewer.user_id, movie_id, content=request.content, rating=request.rating, title=request.title,
            has_spoiler=request.has_spoiler)
    except ReviewError as exc:
        raise HTTPException(422, str(exc))
    signal = None
    if rating_changed:
        result = InteractionProcessor(db).record(viewer.user_id, [InteractionInput(
            movie_id=movie_id, event_type="RATING", rating=request.rating,
            source_record_key=f"app:{viewer.user_id}:review:{review.review_id}:{review.updated_at.timestamp()}")])
        signal = {"session_id": result.session_id, "refreshes": result.refreshes, "jobs": result.jobs}
    return {"review_id": review.review_id, "status": review.status, "recommender_signal": signal}


@reviews_router.delete("/movies/{movie_id}/review")
def delete_review(movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    return {"deleted": ReviewService(db).delete_own(viewer.user_id, movie_id)}


@reviews_router.post("/reviews/{review_id}/helpful")
def toggle_helpful(review_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    try:
        return ReviewService(db).toggle_helpful(review_id, viewer.user_id)
    except ReviewError as exc:
        raise HTTPException(422, str(exc))


@reviews_router.post("/reviews/{review_id}/report", status_code=status.HTTP_201_CREATED)
def report_review(review_id: int, request: ReportIn, db: Session = Depends(get_db),
                  viewer: Viewer = Depends(get_viewer)):
    try:
        return {"report_count": ReviewService(db).report(review_id, viewer.user_id, request.reason)}
    except ReviewError as exc:
        raise HTTPException(422, str(exc))


@reviews_router.get("/me/reviews")
def my_reviews(db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    return ReviewService(db).mine(viewer.user_id)


@notifications_router.get("")
def list_notifications(db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer),
                       unread_only: bool = False, limit: int = Query(30, ge=1, le=100)):
    service = NotificationService(db)
    items = [{"notification_id": n.notification_id, "kind": n.kind, "title": n.title, "body": n.body,
              "movie_id": n.movie_id, "link": n.link, "is_read": n.is_read, "created_at": n.created_at}
             for n in service.list(viewer.user_id, unread_only=unread_only, limit=limit)]
    return {"items": items, "unread": service.unread_count(viewer.user_id)}


@notifications_router.get("/unread-count")
def unread_count(db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    return {"unread": NotificationService(db).unread_count(viewer.user_id)}


@notifications_router.post("/read")
def mark_read(request: NotificationsReadIn, db: Session = Depends(get_db), viewer: Viewer = Depends(get_viewer)):
    return {"updated": NotificationService(db).mark_read(viewer.user_id, request.ids)}
