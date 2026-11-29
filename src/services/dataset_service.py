
from sqlalchemy.orm import Session

from src.models.dataset_version import DatasetVersion
from src.models.interaction import Interaction
from src.repositories.dataset_repository import DatasetRepository


class DatasetService:
    def __init__(self, db: Session):
        self.db = db
        self.dataset_repo = DatasetRepository(db)

    def create_dataset_version(
        self,
        *,
        version_name: str,
        source_name: str,
        split_strategy: str,
        split_config: dict,
    ) -> DatasetVersion:
        try:
            dataset = self.dataset_repo.create_version(
                version_name=version_name,
                source_name=source_name,
                split_strategy=split_strategy,
                split_config=split_config,
            )

            self.db.commit()
            self.db.refresh(dataset)

            return dataset

        except Exception:
            self.db.rollback()
            raise

    def get_dataset(
        self,
        dataset_id: int,
    ) -> DatasetVersion | None:
        return self.dataset_repo.get_by_id(dataset_id)

    def get_dataset_by_name(
        self,
        version_name: str,
    ) -> DatasetVersion | None:
        return self.dataset_repo.get_by_name(version_name)

    def list_datasets(
        self,
        *,
        offset: int = 0,
        limit: int = 100,
    ) -> list[DatasetVersion]:
        return self.dataset_repo.list_versions(
            offset=offset,
            limit=limit,
        )

    def add_interactions(
        self,
        *,
        dataset_id: int,
        assignments: list[tuple[int, str]],
    ) -> int:
        try:
            items = self.dataset_repo.add_interactions(
                dataset_id=dataset_id,
                assignments=assignments,
            )

            self.db.commit()

            return len(items)

        except Exception:
            self.db.rollback()
            raise

    def get_interactions_by_split(
        self,
        dataset_id: int,
        split_type: str,
        *,
        offset: int = 0,
        limit: int = 1000,
    ) -> list[Interaction]:
        return self.dataset_repo.list_by_split(
            dataset_id,
            split_type,
            offset=offset,
            limit=limit,
        )

    def get_split_counts(
        self,
        dataset_id: int,
    ) -> dict[str, int]:
        return self.dataset_repo.get_split_counts(dataset_id)
