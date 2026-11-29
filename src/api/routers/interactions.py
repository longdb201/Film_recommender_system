from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api.dependencies.auth import get_current_user
from src.core.database import get_db
from src.models.user import User
from src.schemas.api import InteractionBatchIn, InteractionIn, RecordResponse
from src.services.interaction_processing import (
    InteractionInput,
    InteractionProcessor,
    InteractionValidationError,
)

router = APIRouter()


def _to_input(user_id: int, item: InteractionIn) -> InteractionInput:
    key = f"app:{user_id}:{item.idempotency_key}" if item.idempotency_key else None
    return InteractionInput(movie_id=item.movie_id, event_type=item.event_type, rating=item.rating,
                            occurred_at=item.occurred_at, source_record_key=key)


def _record(db: Session, user: User, items: list[InteractionIn]) -> RecordResponse:
    try:
        result = InteractionProcessor(db).record(user.user_id, [_to_input(user.user_id, i) for i in items])
    except InteractionValidationError as exc:
        raise HTTPException(422, str(exc))
    return RecordResponse(
        items=[o.__dict__ for o in result.outcomes],
        session_id=result.session_id,
        session_version=result.session_version,
        sessions_opened=result.sessions_opened,
        refreshes=result.refreshes,
        background_jobs=result.jobs,
        engine_ready=result.engine_ready,
    )


@router.post("", response_model=RecordResponse, status_code=status.HTTP_201_CREATED)
def create_interaction(
    request: InteractionIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Record one interaction of the current user and update the session state."""
    return _record(db, current_user, [request])


@router.post("/batch", response_model=RecordResponse, status_code=status.HTTP_201_CREATED)
def create_interactions(
    request: InteractionBatchIn,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Record many interactions in one transaction (processed in time order)."""
    return _record(db, current_user, request.items)
