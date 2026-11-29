
from sqlalchemy import select

from src.core.database import SessionLocal
from src.models.movie_genre import MovieGenre
from src.repositories.genre_repository import GenreRepository


def test_genre_repository():
    db = SessionLocal()

    try:
        repo = GenreRepository(db)

        # 1. Lấy danh sách thể loại
        genres = repo.list_genres()
        assert len(genres) > 0

        genre = genres[0]

        # 2. Tìm theo ID
        found_by_id = repo.get_by_id(genre.genre_id)

        assert found_by_id is not None
        assert found_by_id.name == genre.name

        # 3. Tìm theo tên
        found_by_name = repo.get_by_name(genre.name)

        assert found_by_name is not None
        assert found_by_name.genre_id == genre.genre_id

        # 4. Lấy một quan hệ phim - thể loại có sẵn
        association = db.scalar(select(MovieGenre).limit(1))
        assert association is not None

        movie_genres = repo.list_by_movie(association.movie_id)

        assert len(movie_genres) > 0
        assert any(
            item.genre_id == association.genre_id
            for item in movie_genres
        )

    finally:
        db.rollback()
        db.close()
