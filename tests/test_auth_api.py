
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from src.main import app
from src.core.database import SessionLocal, get_db
from src.core.security import decode_access_token
from src.models.account import Account
from src.models.user import User


@pytest.fixture
def api_client():
    """
    Use a separate SQLAlchemy session for API requests.
    """
    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def test_user(api_client, db_session):
    """
    Create a test user through the real registration API.
    Clean up Account and User after the test.
    """
    email = f"test_{uuid4().hex}@example.com"
    password = "Password123"

    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
            "display_name": "API Test User",
        },
    )

    assert response.status_code == 201

    user_id = response.json()["user_id"]

    yield {
        "email": email,
        "password": password,
        "user_id": user_id,
    }

    account = db_session.scalar(
        select(Account).where(Account.user_id == user_id)
    )

    user = db_session.get(User, user_id)

    if account is not None:
        db_session.delete(account)

    if user is not None:
        db_session.delete(user)

    db_session.commit()


def login_and_get_token(client, email, password):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 200

    return response.json()["access_token"]


# -------------------------
# REGISTER TESTS
# -------------------------

def test_register_success(api_client, db_session):
    email = f"register_{uuid4().hex}@example.com"

    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "Password123",
            "display_name": "Register Test",
        },
    )

    assert response.status_code == 201

    user_id = response.json()["user_id"]

    assert response.json()["email"] == email

    account = db_session.scalar(
        select(Account).where(Account.user_id == user_id)
    )

    user = db_session.get(User, user_id)

    assert account is not None
    assert user is not None
    assert account.email == email
    assert account.password_hash != "Password123"
    assert user.user_type == "APP"

    # Cleanup
    db_session.delete(account)
    db_session.delete(user)
    db_session.commit()


def test_register_duplicate_email(api_client, test_user):
    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": test_user["email"],
            "password": "Password123",
        },
    )

    assert response.status_code == 400


def test_register_short_password(api_client):
    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": f"short_{uuid4().hex}@example.com",
            "password": "123",
        },
    )

    assert response.status_code == 422


# -------------------------
# LOGIN TESTS
# -------------------------

def test_login_success(api_client, test_user):
    token = login_and_get_token(
        api_client,
        test_user["email"],
        test_user["password"],
    )

    payload = decode_access_token(token)

    assert payload is not None
    assert payload["sub"] == str(test_user["user_id"])
    assert payload["type"] == "access"


def test_login_wrong_password(api_client, test_user):
    response = api_client.post(
        "/api/v1/auth/login",
        json={
            "email": test_user["email"],
            "password": "WrongPassword123",
        },
    )

    assert response.status_code == 401


def test_login_nonexistent_email(api_client):
    response = api_client.post(
        "/api/v1/auth/login",
        json={
            "email": f"missing_{uuid4().hex}@example.com",
            "password": "Password123",
        },
    )

    assert response.status_code == 401


# -------------------------
# AUTHENTICATION TESTS
# -------------------------

def test_me_without_token(api_client):
    response = api_client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_me_with_valid_token(api_client, test_user):
    token = login_and_get_token(
        api_client,
        test_user["email"],
        test_user["password"],
    )

    response = api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 200
    assert response.json()["user_id"] == test_user["user_id"]
    assert response.json()["display_name"] == "API Test User"

    assert "password_hash" not in response.json()


def test_me_with_invalid_token(api_client):
    response = api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": "Bearer invalid-token",
        },
    )

    assert response.status_code == 401


def test_me_with_inactive_account(
    api_client,
    test_user,
    db_session,
):
    token = login_and_get_token(
        api_client,
        test_user["email"],
        test_user["password"],
    )

    account = db_session.scalar(
        select(Account).where(
            Account.user_id == test_user["user_id"]
        )
    )

    account.is_active = False
    db_session.commit()

    response = api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 401
