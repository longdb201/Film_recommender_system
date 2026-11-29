from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, String, DateTime, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = {"schema": "ml"}

    dataset_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    version_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        unique=True,
    )

    source_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    split_strategy: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    split_config: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("NOW()"),
    )

    dataset_interactions: Mapped[list["DatasetInteraction"]] = relationship(
        back_populates="dataset_version",
    )

    model_runs: Mapped[list["ModelRun"]] = relationship(
        back_populates="dataset_version",
    )