# MovieLens Recommender

Two-Pool Session-aware Hybrid Recommendation — React + FastAPI + PostgreSQL, MovieLens 1M.
Full system description (Vietnamese): [details.md](details.md).

- **Preference Pool**: SVD / matrix factorization (ALS) → long-term taste, 800 movies per user.
- **Exploration Pool**: unexplored / adjacent / distant genres with a quality gate, 200 movies per user, updated incrementally inside each session.
- **Ranking**: `alpha_t * S_P + beta_t * S_S + gamma * S_E` with session-adaptive weights; variants M1–M4 for comparison.
- **No retraining per interaction**: sessions update in the write transaction, users are refreshed in background by fold-in, full retraining is a versioned offline snapshot.
- **Product features (v2.1)**: smart search (MovieLens title normalisation, autocomplete, spelling correction, multi-criteria filters), charts and themed collections, watchlist / favourites / personal collections, reviews with spoiler tags and moderation, several profiles per account with a kids mode, mood-based recommendations, *Surprise me*, in-app notifications, admin CMS / users / dashboard. See section 16 of [details.md](details.md) (including which suggested features are not feasible without video content or payments).

## Setup (PowerShell)

1. `Copy-Item .env.example .env` and set `SECRET_KEY`.
2. Download MovieLens 1M from https://grouplens.org/datasets/movielens/1m/ and extract `users.dat`, `movies.dat`, `ratings.dat` into `data/ml-1m/`.
3. `docker compose up -d db`
4. `py -3.13 -m venv .venv` then `.\.venv\Scripts\Activate.ps1`
5. `pip install -r requirements.txt`
6. `python -m scripts.migrate` (applies `sql/001_init.sql`, `sql/002_recommendation_engine.sql`)
7. `python -m scripts.import_movielens --data-dir data/ml-1m`
8. `python -m scripts.build_dataset --version ml1m-v2`
9. `python -m scripts.run_offline_pipeline` (≈ 4–5 minutes; activates the snapshot)
10. `python -m scripts.create_admin --email admin@example.com --password "<password>"`

## Run

- API (+ embedded background worker): `uvicorn src.main:app --reload` → http://localhost:8000/docs
- Frontend: `cd frontend; npm install; npm run dev` → http://localhost:5173 (proxies `/api` to port 8000)
- Separate worker (optional, set `RUN_EMBEDDED_WORKER=false` for the API): `python -m scripts.run_worker`

## Tools

| Command | Purpose |
|---|---|
| `python -m pytest` | unit + integration tests (integration tests need an active snapshot) |
| `python -m scripts.run_evaluation [--max-users 0] [--set ranking.gamma=0.3]` | offline evaluation of M1–M4 on TEST |
| `python -m scripts.run_simulation NEW_USER --count 20` | simulation scenarios (`BULK_INTERACTIONS`, `NEW_USER`, `EXISTING_USER_ADD_INTERACTION`, `NEW_MOVIE`) |
| `python -m scripts.run_simulation --reset` | delete all simulator-generated data |
| `python -m scripts.run_offline_pipeline --cleanup 2` | retrain + keep the 2 newest snapshots |
| `python -m scripts.run_experiments [--sample 2500] [--workers 2]` | parameter study on VALIDATION: evidence for every parameter (≈1–1.5 h), shown in Admin → "Thực nghiệm tham số" |
| `python -m scripts.validate_combination` | paired VALIDATION check of all recommended changes together |
| `python -m scripts.confirm_parameters` | build a clean snapshot with the recommended changes and confirm them on TEST |

## Data split

`PER_USER_CHRONOLOGICAL` (dataset `ml1m-v2`): 100 users fully reserved for simulation; for every other
user the most recent 30% → SIMULATION and the rest 70/10/20 → TRAIN/VALIDATION/TEST in time order
(48.0 / 6.9 / 13.7 / 31.4 % overall). Split membership is versioned in `ml.dataset_interactions`.
The older `ml1m-v1` (global chronological) is kept for reference only.
