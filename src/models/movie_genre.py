
from sqlalchemy import BigInteger, SmallInteger, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.base import Base


class MovieGenre(Base):
    __tablename__ = "movie_genres"
    __table_args__ = {"schema": "core"}

    movie_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey(
            "core.movies.movie_id",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    genre_id: Mapped[int] = mapped_column(
        SmallInteger,
        ForeignKey("core.genres.genre_id"),
        primary_key=True,
    )

    movie: Mapped["Movie"] = relationship(
        back_populates="movie_genres",
    )

    genre: Mapped["Genre"] = relationship(
        back_populates="movie_genres",
    )
