from src.core.database import SessionLocal
from src.repositories.user_repository import UserRepository


def test_user_repository():
    db = SessionLocal()

    try:
        repo = UserRepository(db)

        user = repo.create(
            user_type="APP",
            display_name="Repository Test",
        )

        assert user.user_id is not None

        found_user = repo.get_by_id(user.user_id)

        assert found_user is not None
        assert found_user.display_name == "Repository Test"

        repo.update(
            found_user,
            display_name="Updated Test",
        )

        assert found_user.display_name == "Updated Test"

        db.rollback()

    finally:
        db.close()