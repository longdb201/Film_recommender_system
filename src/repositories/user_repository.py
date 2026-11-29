from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models.user import User


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        *,
        user_type: str = "APP",
        source_user_id: int | None = None,
        gender: str | None = None,
        age_group: int | None = None,
        occupation_code: int | None = None,
        zip_code: str | None = None,
        display_name: str | None = None,
    ) -> User:
        user = User(
            user_type=user_type,
            source_user_id=source_user_id,
            gender=gender,
            age_group=age_group,
            occupation_code=occupation_code,
            zip_code=zip_code,
            display_name=display_name,
        )

        self.db.add(user)
        self.db.flush()

        return user

    def get_by_id(self, user_id: int) -> User | None:
        stmt = select(User).where(User.user_id == user_id)
        return self.db.scalar(stmt)

    def get_by_source_user_id(
        self,
        source_user_id: int,
    ) -> User | None:
        stmt = select(User).where(
            User.source_user_id == source_user_id
        )
        return self.db.scalar(stmt)

    def list_users(
        self,
        *,
        user_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[User]:
        stmt = select(User)

        if user_type is not None:
            stmt = stmt.where(User.user_type == user_type)

        stmt = (
            stmt
            .order_by(User.user_id)
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def update(
        self,
        user: User,
        **fields,
    ) -> User:
        allowed_fields = {
            "gender",
            "age_group",
            "occupation_code",
            "zip_code",
            "display_name",
        }

        invalid_fields = set(fields) - allowed_fields

        if invalid_fields:
            raise ValueError(
                f"Unsupported user fields: {sorted(invalid_fields)}"
            )

        for field, value in fields.items():
            setattr(user, field, value)

        self.db.flush()

        return user