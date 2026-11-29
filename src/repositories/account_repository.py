from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from src.models.account import Account
from src.models.product import AccountProfile


class AccountRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        *,
        user_id: int,
        email: str,
        password_hash: str,
    ) -> Account:

        account = Account(
            user_id=user_id,
            email=email,
            password_hash=password_hash,
            is_active=True,
        )

        self.db.add(account)
        self.db.flush()

        return account

    def get_by_id(
        self,
        account_id: int,
    ) -> Account | None:

        stmt = select(Account).where(
            Account.account_id == account_id
        )

        return self.db.scalar(stmt)

    def get_by_email(
        self,
        email: str,
    ) -> Account | None:

        stmt = select(Account).where(
            Account.email == email
        )

        return self.db.scalar(stmt)

    def get_by_user_id(
        self,
        user_id: int,
    ) -> Account | None:
        """Account owning this user: its primary user or one of its profiles."""

        profile_account = (
            select(AccountProfile.account_id)
            .where(AccountProfile.user_id == user_id)
            .scalar_subquery()
        )

        stmt = select(Account).where(
            or_(
                Account.user_id == user_id,
                Account.account_id == profile_account,
            )
        )

        return self.db.scalar(stmt)

    def update_is_active(
        self,
        account: Account,
        is_active: bool,
    ) -> Account:

        account.is_active = is_active

        self.db.flush()

        return account