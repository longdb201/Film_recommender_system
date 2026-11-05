from sqlalchemy import (
    CheckConstraint,
    BigInteger,
    SmallInteger,
    String,
    CHAR,
    DateTime,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "user_type IN ('MOVIELENS', 'APP', 'SIMULATOR')",
            name="users_user_type_check",
        ),
        {"schema": "core"},
    )

    user_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    source_user_id: Mapped[int | None] = mapped_column(
        BigInteger,
        unique=True,
        nullable=True,
    )

    user_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        server_default=text("'MOVIELENS'"),
    )

    gender: Mapped[str | None] = mapped_column(
        CHAR(1),
        nullable=True,
    )

    age_group: Mapped[int | None] = mapped_column(
        SmallInteger,
        nullable=True,
    )

    occupation_code: Mapped[int | None] = mapped_column(
        SmallInteger,
        nullable=True,
    )

    zip_code: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    display_name: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    interactions: Mapped[list["Interaction"]] = relationship(
        back_populates="user",
    )

