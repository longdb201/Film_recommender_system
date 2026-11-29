"""Execute simulation runs recorded in sim.simulation_runs."""

from __future__ import annotations

import traceback

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.services.engine_context import engine_cache
from src.services.simulation_service import SimulationService
from src.simulation.scenarios import Scenarios

SCENARIOS = {
    "BULK_INTERACTIONS": "bulk_interactions",
    "NEW_USER": "new_user",
    "EXISTING_USER_ADD_INTERACTION": "existing_user_add_interaction",
    "NEW_MOVIE": "new_movie",
}


class SimulationRunner:
    def __init__(self, db: Session):
        self.db = db
        self.service = SimulationService(db)

    def run(self, simulation_run_id: int) -> dict:
        run = self.service.get_run(simulation_run_id)
        if run is None:
            raise ValueError(f"Simulation run {simulation_run_id} not found")
        if run.scenario_type not in SCENARIOS:
            raise ValueError(f"Unknown scenario {run.scenario_type}")
        if run.status == "PENDING":
            run = self.service.start_run(simulation_run_id)
        ctx = engine_cache.get(self.db)
        try:
            scenarios = Scenarios(self.db, run, ctx.dataset_id)
            inserted, result = getattr(scenarios, SCENARIOS[run.scenario_type])()
            result = {"pipeline_run_id": ctx.pipeline_run_id, **result}
            self.service.complete_run(simulation_run_id, inserted_count=inserted, result=_jsonable(result))
            return {"simulation_run_id": simulation_run_id, "inserted_count": inserted}
        except Exception as exc:
            self.db.rollback()
            inserted = self.db.execute(
                text("SELECT COUNT(*) FROM core.interactions WHERE simulation_run_id = :s"),
                {"s": simulation_run_id},
            ).scalar()
            self.service.fail_run(simulation_run_id, inserted_count=int(inserted or 0),
                                  error_message=f"{exc.__class__.__name__}: {exc}\n{traceback.format_exc(limit=6)}")
            raise


def _jsonable(value):
    """Convert numpy / datetime values so the result fits in JSONB."""
    import datetime

    import numpy as np

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return value


def reset_simulation_data(db: Session) -> dict:
    """Remove everything created by simulations (keeps sim.simulation_runs history).

    Long-term state computed from simulated interactions is rolled back too:
    non-OFFLINE generations of affected users are deleted and a REFRESH_USER job
    recomputes their profile and pools from the remaining (real) data.
    """
    from src.services.job_service import JobService

    counts = {}
    affected = list(db.execute(text(
        "SELECT DISTINCT i.user_id FROM core.interactions i JOIN core.users u ON u.user_id = i.user_id "
        "WHERE i.source = 'SIMULATOR' AND u.user_type <> 'SIMULATOR'")).scalars())
    counts["generations"] = db.execute(text(
        "DELETE FROM app.candidate_generations WHERE trigger_type <> 'OFFLINE' AND user_id = ANY(:u)"),
        {"u": affected}).rowcount
    counts["sessions"] = db.execute(text(
        """
        DELETE FROM app.user_sessions WHERE session_id IN (
            SELECT DISTINCT si.session_id FROM app.session_interactions si
            JOIN core.interactions i ON i.interaction_id = si.interaction_id
            WHERE i.source = 'SIMULATOR')
        """
    )).rowcount
    counts["interactions"] = db.execute(text("DELETE FROM core.interactions WHERE source = 'SIMULATOR'")).rowcount
    counts["users"] = db.execute(text("DELETE FROM core.users WHERE user_type = 'SIMULATOR'")).rowcount
    counts["movies"] = db.execute(text(
        "DELETE FROM core.movies WHERE source_movie_id IS NULL AND title LIKE '[SIM]%'")).rowcount
    jobs = JobService(db)
    for user_id in affected:
        jobs.enqueue("REFRESH_USER", {"user_id": int(user_id)}, dedup_key=f"user:{user_id}")
    counts["refresh_jobs"] = len(affected)
    db.commit()
    engine_cache.invalidate()
    return counts
