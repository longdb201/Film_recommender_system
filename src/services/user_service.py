from sqlalchemy.orm import Session

from src.repositories.user_repository import UserRepository
from src.models.user import User


class UserService:
    def __init__(self, db: Session):
        self.db = db
        self.user_repo = UserRepository(db)

    def create_user(self, **user_data) -> User:
        try:
            user = self.user_repo.create(**user_data)

            self.db.commit()
            self.db.refresh(user)

            return user

        except Exception:
            self.db.rollback()
            raise

    def update_user(
        self,
        user_id: int,
        **fields,
    ) -> User | None:
        try:
            user = self.user_repo.get_by_id(user_id)

            if user is None:
                return None

            self.user_repo.update(user, **fields)

            self.db.commit()
            self.db.refresh(user)

            return user

        except Exception:
            self.db.rollback()
            raise