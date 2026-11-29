
from src.repositories.model_run_repository import (
    ModelRunRepository,
)


def test_model_run_repository(db_session):

    repository = ModelRunRepository(db_session)

    try:
        # Create
        model_run = repository.create(
            model_name="LightGCN",
            model_version="v1",
            dataset_id=None,
            parameters={
                "embedding_dim": 64,
                "learning_rate": 0.001,
                "epochs": 20,
            },
        )

        db_session.flush()

        assert model_run.model_run_id is not None
        assert model_run.status == "PENDING"
        assert model_run.metrics == {}

        model_run_id = model_run.model_run_id

        # Get by ID
        retrieved = repository.get_by_id(model_run_id)

        assert retrieved is not None
        assert retrieved.model_name == "LightGCN"

        # Update status
        repository.update_status(
            retrieved,
            "RUNNING",
        )

        assert retrieved.status == "RUNNING"

        # Update metrics
        repository.update_metrics(
            retrieved,
            {
                "rmse": 0.85,
                "mae": 0.68,
            },
        )

        assert retrieved.metrics["rmse"] == 0.85

        # List
        runs = repository.list_runs(
            model_name="LightGCN",
        )

        assert any(
            run.model_run_id == model_run_id
            for run in runs
        )

    finally:
        db_session.rollback()
