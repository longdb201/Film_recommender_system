import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://movielens:change_me_local@localhost:5432/movielens_db",
)

# Authentication. SECRET_KEY is preferred; JWT_SECRET_KEY is accepted for
# compatibility with older .env files.
SECRET_KEY = os.getenv("SECRET_KEY") or os.getenv("JWT_SECRET_KEY")
ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY is not configured")

# Recommendation engine artifacts (SVD factors, pipeline metadata).
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", str(BASE_DIR / "artifacts")))

# Background processing. The embedded worker runs inside the API process,
# which is convenient for development; production can run
# `python -m scripts.run_worker` instead and disable it.
RUN_EMBEDDED_WORKER = _env_bool("RUN_EMBEDDED_WORKER", True)
WORKER_POLL_SECONDS = float(os.getenv("WORKER_POLL_SECONDS", "2"))
SESSION_EXPIRY_INTERVAL_SECONDS = float(
    os.getenv("SESSION_EXPIRY_INTERVAL_SECONDS", "300")
)

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
