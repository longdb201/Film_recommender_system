
from sqlalchemy.orm import Session

from src.models.genre import Genre
from src.repositories.genre_repository import GenreRepository


class GenreService:
    def __init__(self, db: Session):
        self.db = db
        self.genre_repo = GenreRepository(db)

    def get_genre(self, genre_id: int) -> Genre | None:
        return self.genre_repo.get_by_id(genre_id)

    def get_genre_by_name(self, name: str) -> Genre | None:
        return self.genre_repo.get_by_name(name)

    def list_genres(self) -> list[Genre]:
        return self.genre_repo.list_genres()

    def get_movie_genres(self, movie_id: int) -> list[Genre]:
        return self.genre_repo.list_by_movie(movie_id)

    def create_genre(self, *, name: str) -> Genre:
        try:
            genre = self.genre_repo.create(name=name)

            self.db.commit()
            self.db.refresh(genre)

            return genre

        except Exception:
            self.db.rollback()
            raise

    def attach_genre(
        self,
        *,
        movie_id: int,
        genre_id: int,
    ) -> None:
        try:
            self.genre_repo.attach_to_movie(
                movie_id=movie_id,
                genre_id=genre_id,
            )
            self.db.commit()

        except Exception:
            self.db.rollback()
            raise

    def detach_genre(
        self,
        *,
        movie_id: int,
        genre_id: int,
    ) -> int:
        try:
            deleted_count = self.genre_repo.detach_from_movie(
                movie_id=movie_id,
                genre_id=genre_id,
            )
            self.db.commit()

            return deleted_count

        except Exception:
            self.db.rollback()
            raise
