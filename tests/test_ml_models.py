from src.models import Base


def test_dataset_interaction_table():
    table = Base.metadata.tables["ml.dataset_interactions"]

    assert set(table.primary_key.columns.keys()) == {
        "dataset_id",
        "interaction_id",
    }

    assert table.c.split_type.nullable is False

    foreign_keys = {
        fk.target_fullname
        for column in table.columns
        for fk in column.foreign_keys
    }

    assert "ml.dataset_versions.dataset_id" in foreign_keys
    assert "core.interactions.interaction_id" in foreign_keys


def test_model_run_table():
    table = Base.metadata.tables["ml.model_runs"]

    assert table.c.model_run_id.primary_key
    assert table.c.dataset_id.nullable is True

    assert table.c.parameters.nullable is False
    assert table.c.metrics.nullable is False

    assert table.c.parameters.server_default is not None
    assert table.c.metrics.server_default is not None

    foreign_keys = {
        fk.target_fullname
        for fk in table.c.dataset_id.foreign_keys
    }

    assert "ml.dataset_versions.dataset_id" in foreign_keys