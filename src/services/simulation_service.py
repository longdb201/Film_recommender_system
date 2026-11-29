
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.models.simulation_run import SimulationRun
from src.models.interaction import Interaction
from src.repositories.simulation_repository import SimulationRepository


class SimulationService:
    def __init__(self, db: Session):
        self.db = db
        self.simulation_repo = SimulationRepository(db)

    def create_run(
        self,
        *,
        scenario_type: str,
        requested_count: int | None = None,
        parameters: dict | None = None,
    ) -> SimulationRun:
        if not scenario_type.strip():
            raise ValueError("scenario_type cannot be empty")

        if requested_count is not None and requested_count < 0:
            raise ValueError("requested_count cannot be negative")

        try:
            simulation_run = self.simulation_repo.create(
                scenario_type=scenario_type,
                requested_count=requested_count,
                parameters=parameters,
            )

            self.db.commit()
            self.db.refresh(simulation_run)

            return simulation_run

        except Exception:
            self.db.rollback()
            raise

    def get_run(
        self,
        simulation_run_id: int,
    ) -> SimulationRun | None:
        return self.simulation_repo.get_by_id(simulation_run_id)

    def list_runs(
        self,
        *,
        status: str | None = None,
        scenario_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[SimulationRun]:
        if status is not None:
            if status not in SimulationRepository.VALID_STATUSES:
                raise ValueError(f"Invalid status: {status}")

        return self.simulation_repo.list_runs(
            status=status,
            scenario_type=scenario_type,
            offset=offset,
            limit=limit,
        )

    def start_run(self, simulation_run_id: int) -> SimulationRun:
        try:
            simulation_run = self._get_existing_run(
                simulation_run_id
            )

            if simulation_run.status != "PENDING":
                raise ValueError(
                    "Only PENDING runs can be started"
                )

            self.simulation_repo.update_status(
                simulation_run,
                status="RUNNING",
                started_at=datetime.now(timezone.utc),
            )

            self.db.commit()
            self.db.refresh(simulation_run)

            return simulation_run

        except Exception:
            self.db.rollback()
            raise

    def update_progress(
        self,
        simulation_run_id: int,
        inserted_count: int,
    ) -> SimulationRun:
        try:
            simulation_run = self._get_existing_run(
                simulation_run_id
            )

            if simulation_run.status != "RUNNING":
                raise ValueError(
                    "Progress can only be updated for RUNNING runs"
                )

            self.simulation_repo.update_inserted_count(
                simulation_run,
                inserted_count,
            )

            self.db.commit()
            self.db.refresh(simulation_run)

            return simulation_run

        except Exception:
            self.db.rollback()
            raise

    def complete_run(
        self,
        simulation_run_id: int,
        *,
        inserted_count: int | None = None,
        result: dict | None = None,
    ) -> SimulationRun:
        try:
            simulation_run = self._get_existing_run(
                simulation_run_id
            )

            if simulation_run.status != "RUNNING":
                raise ValueError(
                    "Only RUNNING runs can be completed"
                )

            if result is not None:
                simulation_run.result = result

            if inserted_count is not None:
                self.simulation_repo.update_inserted_count(
                    simulation_run,
                    inserted_count,
                )

            self.simulation_repo.update_status(
                simulation_run,
                status="COMPLETED",
                completed_at=datetime.now(timezone.utc),
            )

            self.db.commit()
            self.db.refresh(simulation_run)

            return simulation_run

        except Exception:
            self.db.rollback()
            raise

    def fail_run(
        self,
        simulation_run_id: int,
        *,
        inserted_count: int | None = None,
        error_message: str | None = None,
        result: dict | None = None,
    ) -> SimulationRun:
        try:
            simulation_run = self._get_existing_run(
                simulation_run_id
            )

            if simulation_run.status != "RUNNING":
                raise ValueError(
                    "Only RUNNING runs can be marked as FAILED"
                )

            if error_message is not None:
                simulation_run.error_message = error_message[:4000]

            if result is not None:
                simulation_run.result = result

            if inserted_count is not None:
                self.simulation_repo.update_inserted_count(
                    simulation_run,
                    inserted_count,
                )

            self.simulation_repo.update_status(
                simulation_run,
                status="FAILED",
                completed_at=datetime.now(timezone.utc),
            )

            self.db.commit()
            self.db.refresh(simulation_run)

            return simulation_run

        except Exception:
            self.db.rollback()
            raise

    def get_run_interactions(
        self,
        simulation_run_id: int,
        *,
        offset: int = 0,
        limit: int = 1000,
    ) -> list[Interaction]:
        return self.simulation_repo.list_interactions(
            simulation_run_id,
            offset=offset,
            limit=limit,
        )

    def _get_existing_run(
        self,
        simulation_run_id: int,
    ) -> SimulationRun:
        simulation_run = self.simulation_repo.get_by_id(
            simulation_run_id
        )

        if simulation_run is None:
            raise ValueError(
                f"Simulation run {simulation_run_id} not found"
            )

        return simulation_run
