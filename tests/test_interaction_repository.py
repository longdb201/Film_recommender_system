
from src.core.database import SessionLocal
from src.repositories.interaction_repository import (
    InteractionRepository,
)


def test_interaction_repository():
    db = SessionLocal()

    try:
        repo = InteractionRepository(db)

        # Lấy một user và movie đã có interaction
        from src.models.interaction import Interaction

        interaction = db.query(Interaction).first()

        assert interaction is not None

        # 1. Lấy interaction theo ID
        found = repo.get_by_id(interaction.interaction_id)

        assert found is not None
        assert found.interaction_id == interaction.interaction_id

        # 2. Lấy lịch sử tương tác của user
        user_history = repo.list_by_user(
            interaction.user_id,
            limit=10,
        )

        assert len(user_history) > 0
        assert all(
            item.user_id == interaction.user_id
            for item in user_history
        )

        # 3. Lấy tương tác của movie
        movie_interactions = repo.list_by_movie(
            interaction.movie_id,
            limit=10,
        )

        assert len(movie_interactions) > 0
        assert all(
            item.movie_id == interaction.movie_id
            for item in movie_interactions
        )

        # 4. Đếm tương tác
        assert repo.count_by_user(interaction.user_id) > 0
        assert repo.count_by_movie(interaction.movie_id) > 0

    finally:
        db.rollback()
        db.close()
