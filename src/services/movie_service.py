
from sqlalchemy.orm import Session

from src.models.movie import Movie
from src.repositories.movie_repository import MovieRepository


class MovieService:
    def __init__(self, db: Session):
        self.db = db
        self.movie_repo = MovieRepository(db)

    def get_movie(self, movie_id: int) -> Movie | None:
        return self.movie_repo.get_by_id(movie_id)

    def search_movies(
        self,
        title: str,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> list[Movie]:
        return self.movie_repo.search_by_title(
            title,
            offset=offset,
            limit=limit,
        )

    def list_movies(
        self,
        *,
        release_year: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[Movie]:
        return self.movie_repo.list_movies(
            release_year=release_year,
            offset=offset,
            limit=limit,
        )

    def create_movie(self, **movie_data) -> Movie:
        try:
            movie = self.movie_repo.create(**movie_data)

            self.db.commit()
            self.db.refresh(movie)

            return movie

        except Exception:
            self.db.rollback()
            raise
