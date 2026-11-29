from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.core.database import get_db
from src.core.security import decode_access_token
from src.models.account import Account
from src.models.user import User
from src.repositories.account_repository import AccountRepository
from src.repositories.user_repository import UserRepository


bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _authenticate(credentials, db) -> tuple[Account, User]:
    if credentials is None:
        raise _unauthorized()

    payload = decode_access_token(credentials.credentials)

    if payload is None:
        raise _unauthorized()

    try:
        user_id = int(payload["sub"])
    except (ValueError, TypeError):
        raise _unauthorized()

    account_repository = AccountRepository(db)
    user_repository = UserRepository(db)

    account = account_repository.get_by_user_id(user_id)

    if account is None or not account.is_active:
        raise _unauthorized()

    user = user_repository.get_by_id(user_id)

    if user is None:
        raise _unauthorized()

    return account, user


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
    db: Session = Depends(get_db),
):
    """Every personalised endpoint identifies the user through the JWT."""
    _, user = _authenticate(credentials, db)
    return user


def get_current_account(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Account:
    account, _ = _authenticate(credentials, db)
    return account


def require_admin(
    account: Account = Depends(get_current_account),
) -> Account:
    if account.role != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator role required",
        )
    return account
