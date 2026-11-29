from uuid import uuid4

import pytest
from sqlalchemy import select

from src.models.account import Account
from src.models.user import User
from src.repositories.account_repository import AccountRepository
from src.core.security import hash_password


def test_account_repository(db_session):

    repository = AccountRepository(db_session)

    # Tìm một user chưa có account
    stmt = (
        select(User.user_id)
        .outerjoin(
            Account,
            User.user_id == Account.user_id,
        )
        .where(Account.account_id.is_(None))
        .limit(1)
    )

    user_id = db_session.scalar(stmt)

    if user_id is None:
        pytest.skip("No user without an account available")

    email = f"test_{uuid4().hex}@example.com"

    try:
        # Create
        account = repository.create(
            user_id=user_id,
            email=email,
            password_hash=hash_password("TestPassword123!"),
        )

        account_id = account.account_id

        assert account_id is not None
        assert account.email == email
        assert account.is_active is True

        # Get by ID
        retrieved = repository.get_by_id(account_id)

        assert retrieved is not None
        assert retrieved.user_id == user_id

        # Get by email
        retrieved = repository.get_by_email(email)

        assert retrieved is not None
        assert retrieved.account_id == account_id

        # Get by user ID
        retrieved = repository.get_by_user_id(user_id)

        assert retrieved is not None

        # Update active status
        repository.update_is_active(
            retrieved,
            False,
        )

        assert retrieved.is_active is False

    finally:
        db_session.rollback()