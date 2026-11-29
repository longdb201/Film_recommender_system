import os

# Tests drive background jobs explicitly; never start the embedded worker.
os.environ["RUN_EMBEDDED_WORKER"] = "false"

from uuid import uuid4  # noqa: E402

import pytest  # noqa: E402
from sqlalchemy import text  # noqa: E402

from src.core.database import SessionLocal  # noqa: E402


@pytest.fixture
def db_session():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.rollback()
        db.close()


def delete_user_data(db, user_id: int) -> None:
    """Remove a test user and everything that references it."""
    db.rollback()
    profile_users = db.execute(text(
        "SELECT p.user_id FROM auth.account_profiles p JOIN auth.accounts a ON a.account_id = p.account_id "
        "WHERE a.user_id = :u"), {"u": user_id}).scalars().all()
    user_ids = sorted(set(profile_users) | {user_id})
    for uid in user_ids:
        db.execute(text("DELETE FROM app.background_jobs WHERE dedup_key = :k"), {"k": f"user:{uid}"})
        db.execute(text("DELETE FROM core.interactions WHERE user_id = :u"), {"u": uid})
    db.execute(text("DELETE FROM auth.accounts WHERE user_id = :u"), {"u": user_id})
    for uid in user_ids:
        db.execute(text("DELETE FROM core.users WHERE user_id = :u"), {"u": uid})
    db.commit()


@pytest.fixture
def engine_ready(db_session):
    active = db_session.execute(text("SELECT pipeline_run_id FROM ml.pipeline_runs WHERE is_active")).scalar()
    if active is None:
        pytest.skip("No active pipeline run: execute scripts.run_offline_pipeline first")
    return active


@pytest.fixture
def api_client():
    from fastapi.testclient import TestClient

    from src.main import app

    with TestClient(app) as client:
        yield client


def _register(client, db, role: str = "USER"):
    email = f"pytest_{uuid4().hex}@example.com"
    password = "Password123"
    response = client.post("/api/v1/auth/register", json={"email": email, "password": password,
                                                          "display_name": "Pytest"})
    assert response.status_code == 201, response.text
    user_id = response.json()["user_id"]
    if role != "USER":
        db.execute(text("UPDATE auth.accounts SET role = :r WHERE user_id = :u"), {"r": role, "u": user_id})
        db.commit()
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"user_id": user_id, "email": email, "headers": {"Authorization": f"Bearer {token}"}}


@pytest.fixture
def app_user(api_client, db_session):
    user = _register(api_client, db_session)
    yield user
    delete_user_data(db_session, user["user_id"])


@pytest.fixture
def admin_user(api_client, db_session):
    user = _register(api_client, db_session, role="ADMIN")
    yield user
    delete_user_data(db_session, user["user_id"])


@pytest.fixture
def second_user(api_client, db_session):
    user = _register(api_client, db_session)
    yield user
    delete_user_data(db_session, user["user_id"])
