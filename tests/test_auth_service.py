
from uuid import uuid4

import pytest

from src.models.account import Account
from src.models.user import User
from src.services.auth_service import (
    AuthService,
    AuthenticationError,
)


def test_auth_service(db_session):
    service = AuthService(db_session)

    email = f"auth_{uuid4().hex}@example.com"
    account = None
    user_id = None

    try:
        # 1. Register
        account = service.register(
            email=email,
            password="TestPassword123!",
            display_name="Test User",
        )

        assert account.account_id is not None
        assert account.email == email
        assert account.is_active is True

        user_id = account.user_id

        # Verify password is hashed, not plaintext.
        assert account.password_hash != "TestPassword123!"

        user = db_session.get(User, user_id)
        assert user is not None
        assert user.user_type == "APP"

        # 2. Login successfully
        logged_in = service.login(
            email=email,
            password="TestPassword123!",
        )

        assert logged_in.account_id == account.account_id

        # 3. Login with wrong password
        with pytest.raises(AuthenticationError):
            service.login(
                email=email,
                password="WrongPassword123!",
            )

        # 4. Duplicate email
        with pytest.raises(ValueError):
            service.register(
                email=email,
                password="AnotherPassword123!",
            )

        # 5. Disable account
        account.is_active = False
        db_session.commit()

        with pytest.raises(AuthenticationError):
            service.login(
                email=email,
                password="TestPassword123!",
            )

    finally:
        # AuthService commits internally, so explicitly clean up.
        db_session.rollback()

        if account is not None:
            db_session.delete(account)
            db_session.commit()

        if user_id is not None:
            user = db_session.get(User, user_id)

            if user is not None:
                db_session.delete(user)
                db_session.commit()
