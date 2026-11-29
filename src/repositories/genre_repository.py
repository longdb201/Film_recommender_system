
from sqlalchemy import select, delete
from sqlalchemy.orm import Session

from src.models.genre import Genre
from src.models.movie_genre import MovieGenre


class GenreRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, genre_id: int) -> Genre | None:
        stmt = select(Genre).where(
            Genre.genre_id == genre_id
        )
        return self.db.scalar(stmt)

    def get_by_name(self, name: str) -> Genre | None:
        stmt = select(Genre).where(
            Genre.name == name
        )
        return self.db.scalar(stmt)

    def list_genres(self) -> list[Genre]:
        stmt = select(Genre).order_by(Genre.name)
        return list(self.db.scalars(stmt).all())

    def list_by_movie(self, movie_id: int) -> list[Genre]:
        stmt = (
            select(Genre)
            .join(
                MovieGenre,
                Genre.genre_id == MovieGenre.genre_id,
            )
            .where(MovieGenre.movie_id == movie_id)
            .order_by(Genre.name)
        )
        return list(self.db.scalars(stmt).all())

    def create(self, *, name: str) -> Genre:
        genre = Genre(name=name)

        self.db.add(genre)
        self.db.flush()

        return genre

    def attach_to_movie(
        self,
        *,
        movie_id: int,
        genre_id: int,
    ) -> None:
        association = MovieGenre(
            movie_id=movie_id,
            genre_id=genre_id,
        )

        self.db.add(association)
        self.db.flush()

    def detach_from_movie(
        self,
        *,
        movie_id: int,
        genre_id: int,
    ) -> int:
        stmt = delete(MovieGenre).where(
            MovieGenre.movie_id == movie_id,
            MovieGenre.genre_id == genre_id,
        )

        result = self.db.execute(stmt)
        return result.rowcount or 0
