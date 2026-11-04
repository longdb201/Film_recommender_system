from src.models import (
    Base,
    SimulationRun,
    DatasetVersion,
    Interaction,
)


def test_simulation_run_table():
    table = Base.metadata.tables["sim.simulation_runs"]

    assert table.c.simulation_run_id.primary_key
    assert table.c.scenario_type.nullable is False
    assert table.c.status.nullable is False
    assert table.c.parameters.nullable is False
    assert table.c.inserted_count.nullable is False


def test_dataset_version_table():
    table = Base.metadata.tables["ml.dataset_versions"]

    assert table.c.dataset_id.primary_key
    assert table.c.version_name.unique is True
    assert table.c.split_config.nullable is False


def test_interaction_simulation_run_foreign_key():
    table = Base.metadata.tables["core.interactions"]

    foreign_keys = {
        fk.target_fullname
        for fk in table.c.simulation_run_id.foreign_keys
    }

    assert "sim.simulation_runs.simulation_run_id" in foreign_keys