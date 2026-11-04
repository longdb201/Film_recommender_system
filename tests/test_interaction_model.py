from sqlalchemy import BigInteger, Numeric, String, DateTime

from src.models import Interaction


def test_interaction_schema():
    assert Interaction.__table__.schema == "core"


def test_interaction_primary_key():
    assert (
        list(Interaction.__table__.primary_key.columns.keys())
        == ["interaction_id"]
    )


def test_interaction_foreign_keys():
    targets = {
        fk.target_fullname
        for fk in Interaction.__table__.foreign_keys
    }

    assert "core.users.user_id" in targets
    assert "core.movies.movie_id" in targets
    assert "sim.simulation_runs.simulation_run_id" in targets


def test_interaction_column_types():
    columns = Interaction.__table__.c

    assert isinstance(columns.interaction_id.type, BigInteger)
    assert isinstance(columns.user_id.type, BigInteger)
    assert isinstance(columns.movie_id.type, BigInteger)
    assert isinstance(columns.rating.type, Numeric)
    assert isinstance(columns.occurred_at.type, DateTime)


def test_interaction_unique_constraint():
    assert Interaction.__table__.c.source_record_key.unique is True


def test_interaction_check_constraints():
    checks = {
        constraint.name
        for constraint in Interaction.__table__.constraints
        if constraint.name
    }

    assert "interactions_check" in checks
    assert "interactions_check1" in checks
    assert "interactions_event_type_check" in checks
    assert "interactions_source_check" in checks
