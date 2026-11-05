
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    String,
    Numeric,
    DateTime,
    ForeignKey,
    CheckConstraint,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class Interaction(Base):
    __tablename__ = "interactions"

    __table_args__ = (
        CheckConstraint(
            """
            (
                event_type = 'RATING'
                AND rating IS NOT NULL
                AND rating >= 0.5
                AND rating <= 5.0
            )
            OR
            (
                event_type <> 'RATING'
                AND rating IS NULL
            )
            """,
            name="interactions_check",
        ),
        CheckConstraint(
            """
            (
                source = 'SIMULATOR'
                AND simulation_run_id IS NOT NULL
            )
            OR
            (
                source <> 'SIMULATOR'
                AND simulation_run_id IS NULL
            )
            """,
            name="interactions_check1",
        ),
        CheckConstraint(
            """
            event_type IN (
                'RATING',
                'VIEW',
                'CLICK',
                'LIKE',
                'DISLIKE'
            )
            """,
            name="interactions_event_type_check",
        ),
        CheckConstraint(
            """
            source IN (
                'MOVIELENS',
                'APP',
                'SIMULATOR'
            )
            """,
            name="interactions_source_check",
        ),
        {"schema": "core"},
    )

    interaction_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("core.users.user_id"),
        nullable=False,
    )

    movie_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("core.movies.movie_id"),
        nullable=False,
    )

    event_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        server_default=text("'RATING'"),
    )

    rating: Mapped[Decimal | None] = mapped_column(
        Numeric(2, 1),
        nullable=True,
    )

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        server_default=text("'MOVIELENS'"),
    )

    simulation_run_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("sim.simulation_runs.simulation_run_id"),
        nullable=True,
    )

    source_record_key: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
        unique=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    # ORM relationships
    user: Mapped["User"] = relationship(
        back_populates="interactions",
    )

    movie: Mapped["Movie"] = relationship(
        back_populates="interactions",
    )

    simulation_run_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("sim.simulation_runs.simulation_run_id"),
        nullable=True,
    )

    simulation_run: Mapped["SimulationRun | None"] = relationship(
        back_populates="interactions",
    )

    dataset_interactions: Mapped[list["DatasetInteraction"]] = relationship(
        back_populates="interaction",
    )
