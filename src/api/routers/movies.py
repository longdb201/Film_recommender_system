from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.api.dependencies.auth import require_admin
from src.api.dependencies.viewer import Viewer, get_optional_viewer
from src.core.database import get_db
from src.models.account import Account
from src.models.genre import Genre
from src.models.movie import Movie
from src.models.movie_genre import MovieGenre
from src.repositories.recommendation_repository import RecommendationRepository
from src.schemas.api import GenreOut, MovieCreateFull, MovieUpdate
from src.services.catalog_index import SearchFilters, movie_index_cache
from src.services.discovery_service import DiscoveryService
from src.services.engine_context import engine_cache
from src.services.job_service import JobService
from src.services.library_service import LibraryService

router = APIRouter()
genres_router = APIRouter()

SORT_PATTERN = "^(relevance|popular|quality|rating|year|title|newest)$"


def _active_pipeline(db: Session) -> int | None:
    return db.execute(text("SELECT pipeline_run_id FROM ml.pipeline_runs WHERE is_active LIMIT 1")).scalar()


def _seen_ids(db: Session, user_id: int) -> set[int]:
    return set(db.execute(text(
        "SELECT DISTINCT movie_id FROM core.interactions WHERE user_id = :u "
        "AND event_type IN ('RATING', 'VIEW', 'LIKE', 'DISLIKE')"), {"u": user_id}).scalars())


def _parse_ids(raw: str | None) -> list[int]:
    if not raw:
        return []
    try:
        return [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(422, "genre_ids phải là danh sách số, ví dụ 1,5,8")


@router.get("")
def search_movies(
    db: Session = Depends(get_db),
    viewer: Viewer = Depends(get_optional_viewer),
    q: str | None = Query(None, max_length=100, description="tên phim, đạo diễn, diễn viên hoặc mô tả"),
    genre_id: int | None = Query(None, description="(tương thích cũ) một thể loại"),
    genre_ids: str | None = Query(None, description="nhiều thể loại, ví dụ 1,5"),
    genre_mode: str = Query("any", pattern="^(any|all)$"),
    year: int | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_rating: float | None = Query(None, ge=0, le=5),
    min_votes: int | None = Query(None, ge=0),
    country: str | None = Query(None, max_length=80),
    max_runtime: int | None = Query(None, ge=1),
    exclude_seen: bool = False,
    include_hidden: bool = False,
    sort: str = Query("relevance", pattern=SORT_PATTERN),
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
):
    ids = _parse_ids(genre_ids) + ([genre_id] if genre_id is not None else [])
    filters = SearchFilters(
        genre_ids=ids, genre_mode=genre_mode,
        year_from=year if year is not None else year_from, year_to=year if year is not None else year_to,
        min_rating=min_rating, min_votes=min_votes, country=country, max_runtime=max_runtime,
        exclude_ids=_seen_ids(db, viewer.user_id) if exclude_seen and viewer.user_id else set(),
        kids_only=viewer.is_kids, include_hidden=include_hidden and viewer.is_admin,
    )
    return DiscoveryService(db).search(q, filters, sort, offset, limit, viewer.user_id)


@router.get("/suggest")
def suggest(q: str = Query(..., min_length=1, max_length=100), db: Session = Depends(get_db),
            viewer: Viewer = Depends(get_optional_viewer)):
    """Autocomplete while typing."""
    return {"query": q, "items": DiscoveryService(db).suggest(q, viewer.is_kids)}


@router.get("/{movie_id}")
def get_movie(movie_id: int, db: Session = Depends(get_db), viewer: Viewer = Depends(get_optional_viewer)):
    discovery = DiscoveryService(db)
    index = discovery.index
    pos = index.pos.get(movie_id)
    if pos is None or (index.hidden[pos] and not viewer.is_admin):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
    if viewer.is_kids and not index.kid_safe[pos]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Nội dung không phù hợp với hồ sơ trẻ em")
    library = LibraryService(db)
    flags = library.flags(viewer.user_id, [movie_id]) if viewer.user_id else None
    movie = discovery.card(pos, flags, detail=True)

    excluded = discovery.excluded_for_viewer(viewer.is_kids) | {movie_id}
    similar = {"ITEM_CF": [], "CONTENT": []}
    pipeline_run_id = _active_pipeline(db)
    if pipeline_run_id is not None:
        for other, sim, kind in RecommendationRepository(db).similar_movies(pipeline_run_id, movie_id, 60):
            if int(other) not in excluded and len(similar[kind]) < 12:
                similar[kind].append((int(other), float(sim)))
    def as_cards(pairs):
        cards = discovery.cards_for_ids([m for m, _ in pairs], viewer.user_id)
        sims = dict(pairs)
        for card in cards:
            card["similarity"] = round(sims[card["movie_id"]], 4)
        return cards

    distribution = {str(k): v for k, v in db.execute(text(
        "SELECT rating::float8, COUNT(*) FROM core.interactions WHERE movie_id = :m AND event_type = 'RATING' "
        "GROUP BY 1 ORDER BY 1"), {"m": movie_id}).all()}
    mine, my_review, my_collections = [], None, []
    if viewer.user_id:
        mine = [dict(r._mapping) for r in db.execute(text(
            "SELECT interaction_id, event_type, rating::float8 AS rating, occurred_at FROM core.interactions "
            "WHERE user_id = :u AND movie_id = :m ORDER BY occurred_at DESC LIMIT 20"),
            {"u": viewer.user_id, "m": movie_id}).all()]
        review = db.execute(text(
            "SELECT review_id, rating::float8 AS rating, title, content, has_spoiler, status, updated_at "
            "FROM app.reviews WHERE user_id = :u AND movie_id = :m"), {"u": viewer.user_id, "m": movie_id}).one_or_none()
        my_review = dict(review._mapping) if review else None
        my_collections = library.collections_with_movie(viewer.user_id, movie_id)
    summary = db.execute(text(
        "SELECT COUNT(*), AVG(rating::float8) FROM app.reviews WHERE movie_id = :m AND status = 'VISIBLE'"),
        {"m": movie_id}).one()
    return {
        **movie,
        "similar_cf": as_cards(similar["ITEM_CF"]),
        "similar_content": as_cards(similar["CONTENT"]),
        "rating_distribution": distribution,
        "my_interactions": mine,
        "my_review": my_review,
        "my_collections": my_collections,
        "review_summary": {"total": int(summary[0]),
                           "average_rating": None if summary[1] is None else round(float(summary[1]), 2)},
    }


# ----------------------------------------------------------------- CMS (admin)
def _check_genres(db: Session, genre_ids: list[int]) -> None:
    known = set(db.scalars(select(Genre.genre_id)))
    unknown = set(genre_ids) - known
    if unknown:
        raise HTTPException(422, f"Unknown genre ids: {sorted(unknown)}")


def _apply_metadata(movie: Movie, data: dict) -> None:
    mapping = {"cast": "cast_members"}
    for key in ("overview", "poster_url", "trailer_url", "directors", "cast", "runtime_minutes", "country",
                "age_rating", "title", "release_year", "is_hidden"):
        if key in data:
            value = data[key]
            if key in ("directors", "cast"):
                value = [v.strip() for v in (value or []) if v and v.strip()]
            elif isinstance(value, str):
                value = value.strip() or None
            setattr(movie, mapping.get(key, key), value)


@router.post("", status_code=status.HTTP_201_CREATED)
def create_movie(request: MovieCreateFull, _: Account = Depends(require_admin), db: Session = Depends(get_db)):
    """Add a movie; content features, quality stats and notifications are prepared in background."""
    _check_genres(db, request.genre_ids)
    movie = Movie(title=request.title.strip(), release_year=request.release_year,
                  source_movie_id=request.source_movie_id)
    _apply_metadata(movie, request.model_dump(exclude={"title", "release_year", "genre_ids", "source_movie_id"},
                                              exclude_unset=True))
    db.add(movie)
    db.flush()
    for genre_id in sorted(set(request.genre_ids)):
        db.add(MovieGenre(movie_id=movie.movie_id, genre_id=genre_id))
    db.commit()
    if _active_pipeline(db) is not None:
        JobService(db).enqueue("REFRESH_MOVIE", {"movie_id": movie.movie_id}, dedup_key=f"new-movie:{movie.movie_id}")
        db.commit()
    engine_cache.invalidate()
    movie_index_cache.invalidate()
    discovery = DiscoveryService(db)
    return discovery.card(discovery.index.pos[movie.movie_id], detail=True)


@router.patch("/{movie_id}")
def update_movie(movie_id: int, request: MovieUpdate, _: Account = Depends(require_admin),
                 db: Session = Depends(get_db)):
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
    data = request.model_dump(exclude_unset=True)
    if "genre_ids" in data and data["genre_ids"] is not None:
        _check_genres(db, data["genre_ids"])
        db.execute(text("DELETE FROM core.movie_genres WHERE movie_id = :m"), {"m": movie_id})
        for genre_id in sorted(set(data.pop("genre_ids"))):
            db.add(MovieGenre(movie_id=movie_id, genre_id=genre_id))
    data.pop("genre_ids", None)
    _apply_metadata(movie, data)
    movie.updated_at = datetime.now(timezone.utc)
    db.commit()
    engine_cache.invalidate()
    movie_index_cache.invalidate()
    discovery = DiscoveryService(db)
    return discovery.card(discovery.index.pos[movie_id], detail=True)


@router.delete("/{movie_id}")
def delete_movie(movie_id: int, _: Account = Depends(require_admin), db: Session = Depends(get_db)):
    """Hard delete only for movies without interactions; otherwise hide the movie instead."""
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Movie not found")
    used = db.execute(text("SELECT COUNT(*) FROM core.interactions WHERE movie_id = :m"), {"m": movie_id}).scalar()
    if used:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Phim đã có {used} tương tác (dữ liệu nguồn của mô hình): hãy ẩn phim thay vì xóa")
    db.execute(text("DELETE FROM core.movies WHERE movie_id = :m"), {"m": movie_id})
    db.commit()
    engine_cache.invalidate()
    movie_index_cache.invalidate()
    return {"deleted": movie_id}


@router.get("/{movie_id}/interactions")
def movie_interactions(
    movie_id: int,
    _: Account = Depends(require_admin),
    db: Session = Depends(get_db),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    """Raw interaction history of a movie (administrators only: other users' data)."""
    rows = db.execute(
        text("SELECT interaction_id, user_id, event_type, rating::float8 AS rating, occurred_at, source "
             "FROM core.interactions WHERE movie_id = :m ORDER BY occurred_at DESC, interaction_id DESC "
             "OFFSET :o LIMIT :l"),
        {"m": movie_id, "o": offset, "l": limit},
    ).all()
    return {"items": [dict(r._mapping) for r in rows], "offset": offset, "limit": limit}


@genres_router.get("", response_model=list[GenreOut])
def list_genres(db: Session = Depends(get_db)):
    return list(db.scalars(select(Genre).order_by(Genre.name)))
