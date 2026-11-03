# MovieLens Recommender

React + FastAPI + PostgreSQL. Current milestone: storage.

## Setup (PowerShell)
1. `Copy-Item .env.example .env`
2. Download MovieLens 1M from https://grouplens.org/datasets/movielens/1m/ and extract `users.dat`, `movies.dat`, `ratings.dat` into `data/ml-1m/`.
3. `docker compose up -d db`
4. `py -3.11 -m venv .venv`
5. `.\.venv\Scripts\Activate.ps1`
6. `pip install -r requirements.txt`
7. `python -m scripts.init_db`
8. `python -m scripts.import_movielens --data-dir data/ml-1m --dataset-version ml1m-v1`

Chronological split: TRAIN 50%, VALIDATION 10%, TEST 10%, SIMULATION 30%.
Split membership is versioned in `ml.dataset_interactions`, not stored on raw interactions.
TEST is held out; SIMULATION is reserved for staged scenario testing.

Suggested branches: `main`, `develop`, `feature/storage-layer`.
