
from uuid import uuid4

from sqlalchemy import select

from src.core.database import SessionLocal
from src.models.interaction import Interaction
from src.repositories.dataset_repository import DatasetRepository


def test_dataset_repository():
    db = SessionLocal()

    try:
        repo = DatasetRepository(db)

        # Lấy interaction có sẵn
        interaction = db.scalar(
            select(Interaction).limit(1)
        )

        assert interaction is not None

        # 1. Tạo dataset version
        version_name = f"test_{uuid4().hex[:12]}"

        dataset = repo.create_version(
            version_name=version_name,
            source_name="MovieLens-1M",
            split_strategy="TEST",
            split_config={
                "train_ratio": 0.8,
                "test_ratio": 0.2,
            },
        )

        # 2. Tìm dataset
        found = repo.get_by_id(dataset.dataset_id)

        assert found is not None
        assert found.version_name == version_name

        # 3. Thêm interaction vào dataset
        repo.add_interactions(
            dataset_id=dataset.dataset_id,
            assignments=[
                (interaction.interaction_id, "TRAIN"),
            ],
        )

        # 4. Lấy interaction theo split
        train_data = repo.list_by_split(
            dataset.dataset_id,
            "TRAIN",
        )

        assert len(train_data) == 1
        assert (
            train_data[0].interaction_id
            == interaction.interaction_id
        )

        # 5. Kiểm tra thống kê
        counts = repo.get_split_counts(
            dataset.dataset_id
        )

        assert counts["TRAIN"] == 1
        assert counts["VALIDATION"] == 0
        assert counts["TEST"] == 0
        assert counts["SIMULATION"] == 0

    finally:
        db.rollback()
        db.close()
