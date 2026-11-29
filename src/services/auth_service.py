from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.core.security import (
    hash_password,
    verify_password,
)
from src.models.account import Account
from src.models.product import AccountProfile, Notification
from src.repositories.account_repository import AccountRepository
from src.repositories.user_repository import UserRepository


class AuthenticationError(Exception):
    """Raised when authentication fails."""


class AuthService:

    MIN_PASSWORD_LENGTH = 8

    def __init__(self, db: Session):
        self.db = db
        self.account_repository = AccountRepository(db)
        self.user_repository = UserRepository(db)

    def register(
        self,
        *,
        email: str,
        password: str,
        display_name: str | None = None,
        gender: str | None = None,
        age_group: int | None = None,
        occupation_code: int | None = None,
        zip_code: str | None = None,
    ) -> Account:
        """
        Register a new APP user and its login account.

        User profile and account are created in one transaction.
        """

        normalized_email = self._normalize_email(email)
        self._validate_password(password)

        existing_account = self.account_repository.get_by_email(
            normalized_email
        )

        if existing_account is not None:
            raise ValueError("Email is already registered")

        password_hash = hash_password(password)

        try:
            # Create the core user profile.
            user = self.user_repository.create(
                user_type="APP",
                display_name=display_name,
                gender=gender,
                age_group=age_group,
                occupation_code=occupation_code,
                zip_code=zip_code,
            )

            # Create the authentication account.
            account = self.account_repository.create(
                user_id=user.user_id,
                email=normalized_email,
                password_hash=password_hash,
            )

            # Primary viewing profile and a welcome notification.
            self.db.add(AccountProfile(
                account_id=account.account_id,
                user_id=user.user_id,
                name=(display_name or normalized_email.split("@")[0])[:60],
                is_primary=True,
            ))
            self.db.add(Notification(
                user_id=user.user_id,
                kind="WELCOME",
                title="Chào mừng bạn đến với hệ thống gợi ý phim!",
                body="Hãy chọn vài thể loại yêu thích và đánh giá những bộ phim bạn đã xem "
                     "để nhận gợi ý phù hợp hơn.",
                link="/stats/taste",
            ))

            self.db.commit()
            self.db.refresh(account)

            return account

        except IntegrityError as exc:
            self.db.rollback()

            # Also handles concurrent registrations that pass
            # the initial email-existence check.
            raise ValueError(
                "Could not register account. "
                "The email may already be registered."
            ) from exc

        except Exception:
            self.db.rollback()
            raise

    def login(
        self,
        *,
        email: str,
        password: str,
    ) -> Account:
        """
        Authenticate an account using email and password.

        Returns the account when authentication succeeds.
        """

        normalized_email = self._normalize_email(email)

        account = self.account_repository.get_by_email(
            normalized_email
        )

        # Use the same error for unknown email, wrong password,
        # and inactive account to avoid revealing account existence.
        if account is None or not account.is_active:
            raise AuthenticationError(
                "Invalid email or password"
            )

        if not verify_password(password, account.password_hash):
            raise AuthenticationError(
                "Invalid email or password"
            )

        return account

    @staticmethod
    def _normalize_email(email: str) -> str:
        if not email or not email.strip():
            raise ValueError("Email cannot be empty")

        return email.strip().lower()

    def _validate_password(self, password: str) -> None:
        if not password:
            raise ValueError("Password cannot be empty")

        if len(password) < self.MIN_PASSWORD_LENGTH:
            raise ValueError(
                f"Password must contain at least "
                f"{self.MIN_PASSWORD_LENGTH} characters"
            )