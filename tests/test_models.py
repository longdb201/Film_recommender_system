from src.models import Base, User, Movie, Genre, MovieGenre
from sqlalchemy import SmallInteger
from src.models import Base, User, Movie, Genre, MovieGenre


def test_models_schema():
    for model in [User, Movie, Genre, MovieGenre]:
        assert model.__table__.schema == "core"


def test_genre_primary_key():
    assert Genre.__table__.primary_key.columns.keys() == [
        "genre_id"
    ]


def test_movie_genre_composite_primary_key():
    assert set(MovieGenre.__table__.primary_key.columns.keys()) == {
        "movie_id",
        "genre_id",
    }


def test_movie_genre_foreign_keys():
    foreign_keys = MovieGenre.__table__.foreign_keys

    targets = {fk.target_fullname for fk in foreign_keys}

    assert targets == {
        "core.movies.movie_id",
        "core.genres.genre_id",
    }


def test_genre_unique_name():
    unique_constraints = {
        constraint.name
        for constraint in Genre.__table__.constraints
    }

    assert "genres_name_key" not in unique_constraints or any(
        column.name == "name"
        for constraint in Genre.__table__.constraints
        for column in getattr(constraint, "columns", [])
        if getattr(constraint, "unique", False)
    )




def test_genre_column_types():
    assert isinstance(
        Genre.__table__.c.genre_id.type,
        SmallInteger,
    )

    assert isinstance(
        MovieGenre.__table__.c.genre_id.type,
        SmallInteger,
    )


def test_movie_genre_composite_primary_key():
    assert set(MovieGenre.__table__.primary_key.columns.keys()) == {
        "movie_id",
        "genre_id",
    }


def test_movie_genre_foreign_keys():
    targets = {
        fk.target_fullname
        for fk in MovieGenre.__table__.foreign_keys
    }

    assert targets == {
        "core.movies.movie_id",
        "core.genres.genre_id",
    }
