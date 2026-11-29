
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.models.model_run import ModelRun
from src.repositories.model_run_repository import (
    ModelRunRepository,
)


class ModelRunService:

    def __init__(self, db: Session):
        self.db = db
        self.repository = ModelRunRepository(db)

    def create_run(
        self,
        *,
        model_name: str,
        model_version: str,
        dataset_id: int | None = None,
        parameters: dict | None = None,
    ) -> ModelRun:

        if not model_name or not model_name.strip():
            raise ValueError("model_name cannot be empty")

        if not model_version or not model_version.strip():
            raise ValueError("model_version cannot be empty")

        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("parameters must be a dictionary")

        try:
            model_run = self.repository.create(
                model_name=model_name,
                model_version=model_version,
                dataset_id=dataset_id,
                parameters=parameters,
            )

            self.db.commit()
            self.db.refresh(model_run)

            return model_run

        except Exception:
            self.db.rollback()
            raise

    def get_run(
        self,
        model_run_id: int,
    ) -> ModelRun | None:

        return self.repository.get_by_id(model_run_id)

    def list_runs(
        self,
        *,
        status: str | None = None,
        model_name: str | None = None,
        dataset_id: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[ModelRun]:

        if status is not None:
            if status not in ModelRunRepository.VALID_STATUSES:
                raise ValueError("Invalid status")

        if offset < 0:
            raise ValueError("offset cannot be negative")

        if limit <= 0:
            raise ValueError("limit must be positive")

        return self.repository.list_runs(
            status=status,
            model_name=model_name,
            dataset_id=dataset_id,
            offset=offset,
            limit=limit,
        )

    def start_run(
        self,
        model_run_id: int,
    ) -> ModelRun:

        try:
            model_run = self._get_existing_run(model_run_id)

            if model_run.status != "PENDING":
                raise ValueError(
                    "Only PENDING runs can be started"
                )

            model_run.started_at = datetime.now(timezone.utc)

            self.repository.update_status(
                model_run,
                "RUNNING",
            )

            self.db.commit()
            self.db.refresh(model_run)

            return model_run

        except Exception:
            self.db.rollback()
            raise

    def update_metrics(
        self,
        model_run_id: int,
        metrics: dict,
    ) -> ModelRun:

        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a dictionary")

        try:
            model_run = self._get_existing_run(model_run_id)

            if model_run.status != "RUNNING":
                raise ValueError(
                    "Metrics can only be updated for RUNNING runs"
                )

            self.repository.update_metrics(
                model_run,
                metrics,
            )

            self.db.commit()
            self.db.refresh(model_run)

            return model_run

        except Exception:
            self.db.rollback()
            raise

    def complete_run(
        self,
        model_run_id: int,
        metrics: dict | None = None,
    ) -> ModelRun:

        if metrics is not None and not isinstance(metrics, dict):
            raise ValueError("metrics must be a dictionary")

        try:
            model_run = self._get_existing_run(model_run_id)

            if model_run.status != "RUNNING":
                raise ValueError(
                    "Only RUNNING runs can be completed"
                )

            if metrics is not None:
                self.repository.update_metrics(
                    model_run,
                    metrics,
                )

            model_run.completed_at = datetime.now(timezone.utc)

            self.repository.update_status(
                model_run,
                "COMPLETED",
            )

            self.db.commit()
            self.db.refresh(model_run)

            return model_run

        except Exception:
            self.db.rollback()
            raise

    def fail_run(
        self,
        model_run_id: int,
        metrics: dict | None = None,
    ) -> ModelRun:

        if metrics is not None and not isinstance(metrics, dict):
            raise ValueError("metrics must be a dictionary")

        try:
            model_run = self._get_existing_run(model_run_id)

            if model_run.status != "RUNNING":
                raise ValueError(
                    "Only RUNNING runs can be marked as failed"
                )

            if metrics is not None:
                self.repository.update_metrics(
                    model_run,
                    metrics,
                )

            model_run.completed_at = datetime.now(timezone.utc)

            self.repository.update_status(
                model_run,
                "FAILED",
            )

            self.db.commit()
            self.db.refresh(model_run)

            return model_run

        except Exception:
            self.db.rollback()
            raise

    def _get_existing_run(
        self,
        model_run_id: int,
    ) -> ModelRun:

        model_run = self.repository.get_by_id(model_run_id)

        if model_run is None:
            raise ValueError(
                f"Model run {model_run_id} does not exist"
            )

        return model_run
