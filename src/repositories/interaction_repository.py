
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from src.models.interaction import Interaction


class InteractionRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        *,
        user_id: int,
        movie_id: int,
        event_type: str,
        occurred_at,
        rating: float | None = None,
        source: str = "APP",
        simulation_run_id: int | None = None,
        source_record_key: str | None = None,
    ) -> Interaction:
        interaction = Interaction(
            user_id=user_id,
            movie_id=movie_id,
            event_type=event_type,
            rating=rating,
            occurred_at=occurred_at,
            source=source,
            simulation_run_id=simulation_run_id,
            source_record_key=source_record_key,
        )

        self.db.add(interaction)
        self.db.flush()

        return interaction

    def create_many(
        self,
        interactions_data: list[dict],
    ) -> list[Interaction]:
        interactions = [
            Interaction(**data)
            for data in interactions_data
        ]

        self.db.add_all(interactions)
        self.db.flush()

        return interactions

    def get_by_id(
        self,
        interaction_id: int,
    ) -> Interaction | None:
        stmt = select(Interaction).where(
            Interaction.interaction_id == interaction_id
        )

        return self.db.scalar(stmt)

    def list_by_user(
        self,
        user_id: int,
        *,
        event_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Interaction]:
        stmt = select(Interaction).where(
            Interaction.user_id == user_id
        )

        if event_type is not None:
            stmt = stmt.where(
                Interaction.event_type == event_type
            )

        stmt = (
            stmt.order_by(
                Interaction.occurred_at.desc(),
                Interaction.interaction_id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def list_by_movie(
        self,
        movie_id: int,
        *,
        event_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Interaction]:
        stmt = select(Interaction).where(
            Interaction.movie_id == movie_id
        )

        if event_type is not None:
            stmt = stmt.where(
                Interaction.event_type == event_type
            )

        stmt = (
            stmt.order_by(
                Interaction.occurred_at.desc(),
                Interaction.interaction_id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def count_by_user(self, user_id: int) -> int:
        stmt = (
            select(func.count())
            .select_from(Interaction)
            .where(Interaction.user_id == user_id)
        )

        return self.db.scalar(stmt) or 0

    def count_by_movie(self, movie_id: int) -> int:
        stmt = (
            select(func.count())
            .select_from(Interaction)
            .where(Interaction.movie_id == movie_id)
        )

        return self.db.scalar(stmt) or 0
