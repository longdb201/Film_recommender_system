
from uuid import uuid4
from datetime import datetime, timezone

from src.core.database import SessionLocal
from src.repositories.simulation_repository import SimulationRepository


def test_simulation_repository():
    db = SessionLocal()

    try:
        repo = SimulationRepository(db)

        scenario_type = f"TEST_{uuid4().hex[:8]}"

        # 1. Tạo simulation run
        run = repo.create(
            scenario_type=scenario_type,
            requested_count=100,
            parameters={
                "description": "Repository test",
            },
        )

        assert run.simulation_run_id is not None
        assert run.status == "PENDING"
        assert run.inserted_count == 0

        # 2. Lấy theo ID
        found = repo.get_by_id(run.simulation_run_id)

        assert found is not None
        assert found.scenario_type == scenario_type

        # 3. Cập nhật trạng thái RUNNING
        started_at = datetime.now(timezone.utc)

        repo.update_status(
            run,
            status="RUNNING",
            started_at=started_at,
        )

        assert run.status == "RUNNING"
        assert run.started_at is not None

        # 4. Cập nhật số lượng đã tạo
        repo.update_inserted_count(
            run,
            inserted_count=50,
        )

        assert run.inserted_count == 50

        # 5. Lọc theo trạng thái
        running_runs = repo.list_runs(
            status="RUNNING",
            scenario_type=scenario_type,
        )

        assert any(
            item.simulation_run_id == run.simulation_run_id
            for item in running_runs
        )

    finally:
        # Repository không commit nên rollback sẽ hủy dữ liệu test.
        db.rollback()
        db.close()
