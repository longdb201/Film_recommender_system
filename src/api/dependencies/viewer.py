"""The viewer of a request: user + account + active profile (kids mode, role)."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies.auth import _authenticate, bearer_scheme
from src.core.database import get_db
from src.models.account import Account
from src.models.product import AccountProfile
from src.models.user import User


@dataclass
class Viewer:
    user: User | None = None
    account: Account | None = None
    profile: AccountProfile | None = None

    @property
    def user_id(self) -> int | None:
        return self.user.user_id if self.user is not None else None

    @property
    def is_kids(self) -> bool:
        return bool(self.profile is not None and self.profile.is_kids)

    @property
    def is_admin(self) -> bool:
        return bool(self.account is not None and self.account.role == "ADMIN" and not self.is_kids)


def _viewer(credentials, db: Session) -> Viewer:
    account, user = _authenticate(credentials, db)
    profile = db.scalar(select(AccountProfile).where(AccountProfile.user_id == user.user_id))
    return Viewer(user=user, account=account, profile=profile)


def get_viewer(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Viewer:
    return _viewer(credentials, db)


def get_optional_viewer(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Viewer:
    """Anonymous viewer when there is no (valid) token: public pages still work."""
    if credentials is None:
        return Viewer()
    try:
        return _viewer(credentials, db)
    except HTTPException:
        return Viewer()
