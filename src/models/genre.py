
from sqlalchemy import SmallInteger, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class Genre(Base):
    __tablename__ = "genres"
    __table_args__ = {"schema": "core"}

    genre_id: Mapped[int] = mapped_column(
        SmallInteger,
        primary_key=True,
        autoincrement=True,
    )

    name: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        unique=True,
    )

    movie_genres: Mapped[list["MovieGenre"]] = relationship(
        back_populates="genre",
    )
