"""Import MovieLens 1M (users, movies, genres, ratings) into schema core.

Source IDs are kept in source_user_id / source_movie_id and mapped to the
internal identity IDs, so the importer never collides with users or movies
created by the application. Re-running is idempotent (upserts by source ID
and by source_record_key). Dataset splitting is a separate step:

    python -m scripts.import_movielens --data-dir data/ml-1m
    python -m scripts.build_dataset --version ml1m-v2
"""

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from src.core.database import engine

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
          "Thriller", "War", "Western"]


def batches(iterator, size=5000):
    batch = []
    for row in iterator:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_users(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            uid, gender, age, occupation, zipcode = line.rstrip("\n").split("::")
            yield dict(source_user_id=int(uid), gender=gender, age_group=int(age),
                       occupation_code=int(occupation), zip_code=zipcode)


def read_movies(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            mid, raw_title, genre_text = line.rstrip("\n").split("::")
            m = re.search(r"\((\d{4})\)\s*$", raw_title)
            yield dict(
                source_movie_id=int(mid),
                title=raw_title[:m.start()].strip() if m else raw_title,
                release_year=int(m.group(1)) if m else None,
                genres=[] if genre_text == "(no genres listed)" else genre_text.split("|"),
            )


def read_ratings(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            uid, mid, rating, ts = line.rstrip("\n").split("::")
            yield int(uid), int(mid), float(rating), datetime.fromtimestamp(int(ts), timezone.utc)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    args = parser.parse_args()
    for name in ("users.dat", "movies.dat", "ratings.dat"):
        if not (args.data_dir / name).exists():
            raise FileNotFoundError(f"Missing {args.data_dir / name}; extract MovieLens 1M there.")

    with engine.begin() as conn:
        for batch in batches(read_users(args.data_dir / "users.dat")):
            conn.execute(text(
                """INSERT INTO core.users(source_user_id, user_type, gender, age_group, occupation_code, zip_code)
                   VALUES (:source_user_id, 'MOVIELENS', :gender, :age_group, :occupation_code, :zip_code)
                   ON CONFLICT (source_user_id) DO UPDATE SET gender = EXCLUDED.gender,
                       age_group = EXCLUDED.age_group, occupation_code = EXCLUDED.occupation_code,
                       zip_code = EXCLUDED.zip_code"""), batch)
        user_map = dict(conn.execute(text(
            "SELECT source_user_id, user_id FROM core.users WHERE user_type = 'MOVIELENS'")).all())

        movie_rows = list(read_movies(args.data_dir / "movies.dat"))
        for batch in batches(iter(movie_rows)):
            conn.execute(text(
                """INSERT INTO core.movies(source_movie_id, title, release_year)
                   VALUES (:source_movie_id, :title, :release_year)
                   ON CONFLICT (source_movie_id) DO UPDATE SET title = EXCLUDED.title,
                       release_year = EXCLUDED.release_year"""),
                [{k: v for k, v in row.items() if k != "genres"} for row in batch])
        movie_map = dict(conn.execute(text(
            "SELECT source_movie_id, movie_id FROM core.movies WHERE source_movie_id IS NOT NULL")).all())

        conn.execute(text("INSERT INTO core.genres(name) VALUES (:name) ON CONFLICT (name) DO NOTHING"),
                     [{"name": g} for g in GENRES])
        genre_ids = dict(conn.execute(text("SELECT name, genre_id FROM core.genres")).all())
        links = ({"movie_id": movie_map[row["source_movie_id"]], "genre_id": genre_ids[g]}
                 for row in movie_rows for g in row["genres"] if g in genre_ids)
        for batch in batches(links):
            conn.execute(text("INSERT INTO core.movie_genres(movie_id, genre_id) VALUES (:movie_id, :genre_id) "
                              "ON CONFLICT DO NOTHING"), batch)

        total = 0
        rows = ({"user_id": user_map[u], "movie_id": movie_map[m], "rating": r, "occurred_at": ts,
                 "source_record_key": f"ml1m:{u}:{m}"}
                for u, m, r, ts in read_ratings(args.data_dir / "ratings.dat"))
        for batch in batches(rows):
            conn.execute(text(
                """INSERT INTO core.interactions(user_id, movie_id, event_type, rating, occurred_at, source,
                                                 source_record_key)
                   VALUES (:user_id, :movie_id, 'RATING', :rating, :occurred_at, 'MOVIELENS', :source_record_key)
                   ON CONFLICT (source_record_key) DO UPDATE SET rating = EXCLUDED.rating,
                       occurred_at = EXCLUDED.occurred_at"""), batch)
            total += len(batch)
    print(f"Imported {len(user_map)} users, {len(movie_map)} movies, {total} ratings. "
          f"Next: python -m scripts.build_dataset --version ml1m-v2")


if __name__ == "__main__":
    main()
