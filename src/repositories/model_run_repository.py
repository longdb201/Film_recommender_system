
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models.model_run import ModelRun


class ModelRunRepository:

    VALID_STATUSES = {
        "PENDING",
        "RUNNING",
        "COMPLETED",
        "FAILED",
    }

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        *,
        model_name: str,
        model_version: str,
        dataset_id: int | None = None,
        parameters: dict | None = None,
    ) -> ModelRun:

        model_run = ModelRun(
            model_name=model_name,
            model_version=model_version,
            dataset_id=dataset_id,
            parameters=parameters or {},
            metrics={},
            status="PENDING",
        )

        self.db.add(model_run)
        self.db.flush()

        return model_run

    def get_by_id(
        self,
        model_run_id: int,
    ) -> ModelRun | None:

        stmt = select(ModelRun).where(
            ModelRun.model_run_id == model_run_id
        )

        return self.db.scalar(stmt)

    def list_runs(
        self,
        *,
        status: str | None = None,
        model_name: str | None = None,
        dataset_id: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[ModelRun]:

        stmt = select(ModelRun)

        if status is not None:
            stmt = stmt.where(
                ModelRun.status == status
            )

        if model_name is not None:
            stmt = stmt.where(
                ModelRun.model_name == model_name
            )

        if dataset_id is not None:
            stmt = stmt.where(
                ModelRun.dataset_id == dataset_id
            )

        stmt = (
            stmt
            .order_by(
                ModelRun.created_at.desc(),
                ModelRun.model_run_id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def update_status(
        self,
        model_run: ModelRun,
        status: str,
    ) -> ModelRun:

        if status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid model run status: {status}"
            )

        model_run.status = status

        self.db.flush()

        return model_run

    def update_metrics(
        self,
        model_run: ModelRun,
        metrics: dict,
    ) -> ModelRun:

        model_run.metrics = metrics

        self.db.flush()

        return model_run

    def update_parameters(
        self,
        model_run: ModelRun,
        parameters: dict,
    ) -> ModelRun:

        model_run.parameters = parameters

        self.db.flush()

        return model_run
