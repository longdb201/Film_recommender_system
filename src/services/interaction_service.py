
from sqlalchemy.orm import Session

from src.models.interaction import Interaction
from src.repositories.interaction_repository import (
    InteractionRepository,
)


class InteractionService:
    def __init__(self, db: Session):
        self.db = db
        self.interaction_repo = InteractionRepository(db)

    def create_interaction(self, **interaction_data) -> Interaction:
        try:
            interaction = self.interaction_repo.create(
                **interaction_data
            )

            self.db.commit()
            self.db.refresh(interaction)

            return interaction

        except Exception:
            self.db.rollback()
            raise

    def create_interactions(
        self,
        interactions_data: list[dict],
    ) -> list[Interaction]:
        try:
            interactions = self.interaction_repo.create_many(
                interactions_data
            )

            self.db.commit()

            return interactions

        except Exception:
            self.db.rollback()
            raise

    def get_interaction(
        self,
        interaction_id: int,
    ) -> Interaction | None:
        return self.interaction_repo.get_by_id(interaction_id)

    def get_user_history(
        self,
        user_id: int,
        *,
        event_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Interaction]:
        return self.interaction_repo.list_by_user(
            user_id,
            event_type=event_type,
            offset=offset,
            limit=limit,
        )

    def get_movie_interactions(
        self,
        movie_id: int,
        *,
        event_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Interaction]:
        return self.interaction_repo.list_by_movie(
            movie_id,
            event_type=event_type,
            offset=offset,
            limit=limit,
        )
