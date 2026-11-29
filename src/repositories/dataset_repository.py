
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from src.models.dataset_version import DatasetVersion
from src.models.dataset_interaction import DatasetInteraction
from src.models.interaction import Interaction


class DatasetRepository:
    VALID_SPLITS = {
        "TRAIN",
        "VALIDATION",
        "TEST",
        "SIMULATION",
    }

    def __init__(self, db: Session):
        self.db = db

    def create_version(
        self,
        *,
        version_name: str,
        source_name: str,
        split_strategy: str,
        split_config: dict,
    ) -> DatasetVersion:
        dataset = DatasetVersion(
            version_name=version_name,
            source_name=source_name,
            split_strategy=split_strategy,
            split_config=split_config,
        )

        self.db.add(dataset)
        self.db.flush()

        return dataset

    def get_by_id(
        self,
        dataset_id: int,
    ) -> DatasetVersion | None:
        stmt = select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset_id
        )
        return self.db.scalar(stmt)

    def get_by_name(
        self,
        version_name: str,
    ) -> DatasetVersion | None:
        stmt = select(DatasetVersion).where(
            DatasetVersion.version_name == version_name
        )
        return self.db.scalar(stmt)

    def list_versions(
        self,
        *,
        offset: int = 0,
        limit: int = 100,
    ) -> list[DatasetVersion]:
        stmt = (
            select(DatasetVersion)
            .order_by(DatasetVersion.dataset_id.desc())
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def add_interactions(
        self,
        *,
        dataset_id: int,
        assignments: list[tuple[int, str]],
    ) -> list[DatasetInteraction]:
        """
        assignments: list of (interaction_id, split_type)
        """

        dataset_interactions = []

        for interaction_id, split_type in assignments:
            if split_type not in self.VALID_SPLITS:
                raise ValueError(
                    f"Invalid split_type: {split_type}"
                )

            item = DatasetInteraction(
                dataset_id=dataset_id,
                interaction_id=interaction_id,
                split_type=split_type,
            )

            dataset_interactions.append(item)

        self.db.add_all(dataset_interactions)
        self.db.flush()

        return dataset_interactions

    def list_by_split(
        self,
        dataset_id: int,
        split_type: str,
        *,
        offset: int = 0,
        limit: int = 1000,
    ) -> list[Interaction]:
        if split_type not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split_type: {split_type}"
            )

        stmt = (
            select(Interaction)
            .join(
                DatasetInteraction,
                DatasetInteraction.interaction_id
                == Interaction.interaction_id,
            )
            .where(
                DatasetInteraction.dataset_id == dataset_id,
                DatasetInteraction.split_type == split_type,
            )
            .order_by(Interaction.interaction_id)
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def get_split_counts(
        self,
        dataset_id: int,
    ) -> dict[str, int]:
        stmt = (
            select(
                DatasetInteraction.split_type,
                func.count(DatasetInteraction.interaction_id),
            )
            .where(
                DatasetInteraction.dataset_id == dataset_id
            )
            .group_by(DatasetInteraction.split_type)
        )

        counts = {
            split: 0
            for split in self.VALID_SPLITS
        }

        for split_type, count in self.db.execute(stmt):
            counts[split_type] = count

        return counts
