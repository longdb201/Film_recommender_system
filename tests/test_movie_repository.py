
from src.core.database import SessionLocal
from src.repositories.movie_repository import MovieRepository


def test_movie_repository():
    db = SessionLocal()

    try:
        repo = MovieRepository(db)

        # 1. Lấy một phim đã tồn tại
        movies = repo.list_movies(limit=5)

        assert len(movies) > 0

        movie = movies[0]

        # 2. Tìm phim theo ID
        found_movie = repo.get_by_id(movie.movie_id)

        assert found_movie is not None
        assert found_movie.movie_id == movie.movie_id

        # 3. Tìm kiếm theo tiêu đề
        search_results = repo.search_by_title(
            movie.title[:3],
            limit=10,
        )

        assert len(search_results) > 0

        # 4. Kiểm tra relationship genres
        for movie_genre in found_movie.movie_genres:
            assert movie_genre.genre is not None
            assert movie_genre.genre.name is not None

    finally:
        db.rollback()
        db.close()
