"""Several viewing profiles per account (decision: one core.users row per profile)."""

from __future__ import annotations

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.core.security import create_access_token
from src.models.account import Account
from src.models.product import AccountProfile
from src.models.user import User

AVATAR_COLORS = ("indigo", "rose", "amber", "emerald", "sky", "violet", "orange", "teal")


class ProfileError(ValueError):
    pass


class ProfileService:
    MAX_PROFILES = 5

    def __init__(self, db: Session):
        self.db = db

    def list(self, account: Account) -> list[AccountProfile]:
        self.ensure_primary(account)
        return list(self.db.scalars(
            select(AccountProfile).where(AccountProfile.account_id == account.account_id)
            .order_by(AccountProfile.is_primary.desc(), AccountProfile.profile_id)
        ))

    def by_user(self, user_id: int) -> AccountProfile | None:
        return self.db.scalar(select(AccountProfile).where(AccountProfile.user_id == user_id))

    def ensure_primary(self, account: Account) -> AccountProfile:
        profile = self.by_user(account.user_id)
        if profile is None:
            user = self.db.get(User, account.user_id)
            name = (user.display_name if user and user.display_name else account.email.split("@")[0])[:60]
            profile = AccountProfile(account_id=account.account_id, user_id=account.user_id, name=name,
                                     is_primary=True, avatar_color=AVATAR_COLORS[0])
            self.db.add(profile)
            self.db.commit()
        return profile

    def _owned(self, account: Account, profile_id: int) -> AccountProfile:
        profile = self.db.get(AccountProfile, profile_id)
        if profile is None or profile.account_id != account.account_id:
            raise ProfileError("Hồ sơ không tồn tại")
        return profile

    def create(self, account: Account, *, name: str, is_kids: bool = False, avatar_color: str | None = None) -> AccountProfile:
        profiles = self.list(account)
        if len(profiles) >= self.MAX_PROFILES:
            raise ProfileError(f"Mỗi tài khoản có tối đa {self.MAX_PROFILES} hồ sơ")
        name = name.strip()
        if not name:
            raise ProfileError("Tên hồ sơ không được để trống")
        user = User(user_type="APP", display_name=name[:120])
        self.db.add(user)
        self.db.flush()
        profile = AccountProfile(
            account_id=account.account_id, user_id=user.user_id, name=name[:60], is_kids=is_kids,
            avatar_color=avatar_color if avatar_color in AVATAR_COLORS else AVATAR_COLORS[len(profiles) % len(AVATAR_COLORS)],
        )
        self.db.add(profile)
        self.db.commit()
        return profile

    def update(self, account: Account, profile_id: int, **fields) -> AccountProfile:
        profile = self._owned(account, profile_id)
        if "name" in fields and fields["name"] is not None:
            name = fields["name"].strip()
            if not name:
                raise ProfileError("Tên hồ sơ không được để trống")
            profile.name = name[:60]
            user = self.db.get(User, profile.user_id)
            user.display_name = profile.name
        if fields.get("is_kids") is not None:
            if profile.is_primary and fields["is_kids"]:
                raise ProfileError("Hồ sơ chính không thể là hồ sơ trẻ em")
            profile.is_kids = bool(fields["is_kids"])
        if fields.get("avatar_color") in AVATAR_COLORS:
            profile.avatar_color = fields["avatar_color"]
        self.db.commit()
        return profile

    def delete(self, account: Account, profile_id: int) -> None:
        profile = self._owned(account, profile_id)
        if profile.is_primary:
            raise ProfileError("Không thể xóa hồ sơ chính")
        user_id = profile.user_id
        # Interactions do not cascade from users (they are the source data): remove them explicitly.
        self.db.execute(text("DELETE FROM core.interactions WHERE user_id = :u"), {"u": user_id})
        self.db.execute(text("DELETE FROM core.users WHERE user_id = :u"), {"u": user_id})
        self.db.commit()

    def switch(self, account: Account, profile_id: int) -> tuple[AccountProfile, str]:
        profile = self._owned(account, profile_id)
        return profile, create_access_token(subject=str(profile.user_id))
