import argparse, re
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import text
from src.core.database import engine

GENRES = ["Action","Adventure","Animation","Children's","Comedy","Crime","Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]

def batches(iterator, size=5000):
    batch=[]
    for row in iterator:
        batch.append(row)
        if len(batch)==size:
            yield batch
            batch=[]
    if batch:
        yield batch

def users(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            uid, gender, age, occupation, zipcode = line.rstrip("\n").split("::")
            yield dict(user_id=int(uid), source_user_id=int(uid), gender=gender, age_group=int(age), occupation_code=int(occupation), zip_code=zipcode)

def movies(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            mid, raw_title, genre_text = line.rstrip("\n").split("::")
            m=re.search(r"\((\d{4})\)\s*$", raw_title)
            yield dict(movie_id=int(mid), source_movie_id=int(mid), title=raw_title[:m.start()].strip() if m else raw_title, release_year=int(m.group(1)) if m else None, genres=[] if genre_text=="(no genres listed)" else genre_text.split("|"))

def ratings(path):
    with path.open(encoding="latin-1") as f:
        for line in f:
            uid, mid, rating, ts = line.rstrip("\n").split("::")
            yield dict(user_id=int(uid), movie_id=int(mid), rating=float(rating), occurred_at=datetime.fromtimestamp(int(ts), timezone.utc), source_record_key=f"ml1m:{uid}:{mid}")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--dataset-version", default="ml1m-v1")
    args=parser.parse_args()
    for name in ("users.dat","movies.dat","ratings.dat"):
        if not (args.data_dir/name).exists():
            raise FileNotFoundError(f"Missing {args.data_dir/name}; extract MovieLens 1M there.")

    with engine.begin() as conn:
        for batch in batches(users(args.data_dir/"users.dat")):
            conn.execute(text("""INSERT INTO core.users(user_id,source_user_id,user_type,gender,age_group,occupation_code,zip_code)
            VALUES(:user_id,:source_user_id,'MOVIELENS',:gender,:age_group,:occupation_code,:zip_code)
            ON CONFLICT(user_id) DO UPDATE SET gender=EXCLUDED.gender,age_group=EXCLUDED.age_group,occupation_code=EXCLUDED.occupation_code,zip_code=EXCLUDED.zip_code"""), batch)

        movie_rows=list(movies(args.data_dir/"movies.dat"))
        for batch in batches(iter(movie_rows)):
            conn.execute(text("""INSERT INTO core.movies(movie_id,source_movie_id,title,release_year)
            VALUES(:movie_id,:source_movie_id,:title,:release_year)
            ON CONFLICT(movie_id) DO UPDATE SET title=EXCLUDED.title,release_year=EXCLUDED.release_year"""),
            [{k:v for k,v in row.items() if k!="genres"} for row in batch])

        conn.execute(text("INSERT INTO core.genres(name) VALUES(:name) ON CONFLICT(name) DO NOTHING"), [{"name":g} for g in GENRES])
        genre_ids=dict(conn.execute(text("SELECT name,genre_id FROM core.genres")).all())
        conn.execute(text("DELETE FROM core.movie_genres"))
        links=({"movie_id":row["movie_id"],"genre_id":genre_ids[g]} for row in movie_rows for g in row["genres"] if g in genre_ids)
        for batch in batches(links):
            conn.execute(text("INSERT INTO core.movie_genres(movie_id,genre_id) VALUES(:movie_id,:genre_id) ON CONFLICT DO NOTHING"), batch)

        for batch in batches(ratings(args.data_dir/"ratings.dat")):
            conn.execute(text("""INSERT INTO core.interactions(user_id,movie_id,event_type,rating,occurred_at,source,source_record_key)
            VALUES(:user_id,:movie_id,'RATING',:rating,:occurred_at,'MOVIELENS',:source_record_key)
            ON CONFLICT(source_record_key) DO UPDATE SET rating=EXCLUDED.rating,occurred_at=EXCLUDED.occurred_at"""), batch)

        conn.execute(text("DELETE FROM ml.dataset_versions WHERE version_name=:v"), {"v":args.dataset_version})
        dataset_id=conn.execute(text("""INSERT INTO ml.dataset_versions(version_name,source_name,split_strategy,split_config)
        VALUES(:v,'MovieLens 1M','GLOBAL_CHRONOLOGICAL',CAST(:cfg AS jsonb)) RETURNING dataset_id"""),
        {"v":args.dataset_version,"cfg":'{"TRAIN":0.5,"VALIDATION":0.1,"TEST":0.1,"SIMULATION":0.3}'}).scalar_one()

        total=conn.execute(text("SELECT COUNT(*) FROM core.interactions WHERE source='MOVIELENS'")).scalar_one()
        n1,n2,n3=int(total*.5),int(total*.6),int(total*.7)
        conn.execute(text("""INSERT INTO ml.dataset_interactions(dataset_id,interaction_id,split_type)
        SELECT :did, interaction_id,
        CASE WHEN rn<=:n1 THEN 'TRAIN' WHEN rn<=:n2 THEN 'VALIDATION'
             WHEN rn<=:n3 THEN 'TEST' ELSE 'SIMULATION' END
        FROM (SELECT interaction_id,ROW_NUMBER() OVER(ORDER BY occurred_at,interaction_id) rn
              FROM core.interactions WHERE source='MOVIELENS') ranked"""),
        {"did":dataset_id,"n1":n1,"n2":n2,"n3":n3})
    print(f"Imported {total} ratings; dataset version={args.dataset_version}")

if __name__=="__main__":
    main()
