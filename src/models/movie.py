
from sqlalchemy import (
    BigInteger,
    SmallInteger,
    String,
    DateTime,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.models.base import Base


class Movie(Base):
    __tablename__ = "movies"
    __table_args__ = {"schema": "core"}

    movie_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=False,
    )

    source_movie_id: Mapped[int | None] = mapped_column(
        BigInteger,
        unique=True,
        nullable=True,
    )

    title: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    release_year: Mapped[int | None] = mapped_column(
        SmallInteger,
        nullable=True,
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )

    movie_genres: Mapped[list["MovieGenre"]] = relationship(
        back_populates="movie",
    )
    
    interactions: Mapped[list["Interaction"]] = relationship(
        back_populates="movie",
    )