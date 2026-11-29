
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models.simulation_run import SimulationRun
from src.models.interaction import Interaction


class SimulationRepository:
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
        scenario_type: str,
        requested_count: int | None = None,
        parameters: dict | None = None,
    ) -> SimulationRun:
        simulation_run = SimulationRun(
            scenario_type=scenario_type,
            status="PENDING",
            requested_count=requested_count,
            inserted_count=0,
            parameters=parameters or {},
        )

        self.db.add(simulation_run)
        self.db.flush()

        return simulation_run

    def get_by_id(
        self,
        simulation_run_id: int,
    ) -> SimulationRun | None:
        stmt = select(SimulationRun).where(
            SimulationRun.simulation_run_id == simulation_run_id
        )

        return self.db.scalar(stmt)

    def list_runs(
        self,
        *,
        status: str | None = None,
        scenario_type: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[SimulationRun]:
        stmt = select(SimulationRun)

        if status is not None:
            stmt = stmt.where(
                SimulationRun.status == status
            )

        if scenario_type is not None:
            stmt = stmt.where(
                SimulationRun.scenario_type == scenario_type
            )

        stmt = (
            stmt.order_by(
                SimulationRun.created_at.desc(),
                SimulationRun.simulation_run_id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())

    def update_status(
        self,
        simulation_run: SimulationRun,
        *,
        status: str,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
    ) -> SimulationRun:
        if status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        simulation_run.status = status

        if started_at is not None:
            simulation_run.started_at = started_at

        if completed_at is not None:
            simulation_run.completed_at = completed_at

        self.db.flush()

        return simulation_run

    def update_inserted_count(
        self,
        simulation_run: SimulationRun,
        inserted_count: int,
    ) -> SimulationRun:
        if inserted_count < 0:
            raise ValueError("inserted_count cannot be negative")

        simulation_run.inserted_count = inserted_count

        self.db.flush()

        return simulation_run

    def list_interactions(
        self,
        simulation_run_id: int,
        *,
        offset: int = 0,
        limit: int = 1000,
    ) -> list[Interaction]:
        stmt = (
            select(Interaction)
            .where(
                Interaction.simulation_run_id == simulation_run_id
            )
            .order_by(Interaction.interaction_id)
            .offset(offset)
            .limit(limit)
        )

        return list(self.db.scalars(stmt).all())
