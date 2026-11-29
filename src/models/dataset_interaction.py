from sqlalchemy import (
    BigInteger,
    String,
    ForeignKey,
    CheckConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class DatasetInteraction(Base):
    __tablename__ = "dataset_interactions"

    __table_args__ = (
        CheckConstraint(
            "split_type IN ('TRAIN', 'VALIDATION', 'TEST', 'SIMULATION')",
            name="dataset_interactions_split_type_check",
        ),
        {"schema": "ml"},
    )

    dataset_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "ml.dataset_versions.dataset_id",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    interaction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "core.interactions.interaction_id",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    split_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    dataset_version: Mapped["DatasetVersion"] = relationship(
        back_populates="dataset_interactions",
    )

    interaction: Mapped["Interaction"] = relationship(
        back_populates="dataset_interactions",
    )