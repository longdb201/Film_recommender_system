"""Background Processing (section 5.3): job handlers and worker loop.

Run standalone:   python -m scripts.run_worker
Or embedded:      started by the FastAPI app when RUN_EMBEDDED_WORKER=true
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import traceback
from collections.abc import Callable

from sqlalchemy.orm import Session

from src.core.config import SESSION_EXPIRY_INTERVAL_SECONDS, WORKER_POLL_SECONDS
from src.core.database import SessionLocal
from src.services.job_service import JobService

logger = logging.getLogger("worker")


def _refresh_user(db: Session, payload: dict) -> dict:
    from src.services.recommendation_service import RecommendationService

    return RecommendationService(db).refresh_user(int(payload["user_id"]))


def _refresh_movie(db: Session, payload: dict) -> dict:
    from src.services.recommendation_service import MovieFeatureService

    return MovieFeatureService(db).refresh_new_movie(int(payload["movie_id"]))


def _refresh_movie_stats(db: Session, payload: dict) -> dict:
    from src.services.recommendation_service import MovieFeatureService

    return MovieFeatureService(db).refresh_stats([int(m) for m in payload["movie_ids"]])


def _expire_sessions(db: Session, payload: dict) -> dict:
    from src.services.engine_context import engine_cache
    from src.services.session_service import SessionService

    ctx = engine_cache.get(db, required=False)
    if ctx is None:
        return {"expired": 0}
    expired = SessionService(db, ctx).expire_stale()
    db.commit()
    return {"expired": expired}


def _run_pipeline(db: Session, payload: dict) -> dict:
    from src.recommendation.config import RecommenderConfig
    from src.recommendation.pipeline.offline import cleanup_pipelines, run_offline_pipeline
    from src.services.engine_context import engine_cache

    cfg = RecommenderConfig().with_overrides(payload.get("overrides") or {})
    run_id = run_offline_pipeline(
        db, dataset_id=payload.get("dataset_id"), cfg=cfg,
        include_online=payload.get("include_online", True), activate=payload.get("activate", True),
        log=logger.info,
    )
    removed = cleanup_pipelines(db, keep=int(payload.get("keep", 2)))
    engine_cache.invalidate()
    return {"pipeline_run_id": run_id, "removed_pipeline_runs": removed}


def _run_simulation(db: Session, payload: dict) -> dict:
    from src.simulation.runner import SimulationRunner

    return SimulationRunner(db).run(int(payload["simulation_run_id"]))


def _run_evaluation(db: Session, payload: dict) -> dict:
    from src.recommendation.evaluation.evaluator import run_evaluation

    return run_evaluation(db, **payload)


HANDLERS: dict[str, Callable[[Session, dict], dict]] = {
    "REFRESH_USER": _refresh_user,
    "REFRESH_MOVIE": _refresh_movie,
    "REFRESH_MOVIE_STATS": _refresh_movie_stats,
    "EXPIRE_SESSIONS": _expire_sessions,
    "RUN_PIPELINE": _run_pipeline,
    "RUN_SIMULATION": _run_simulation,
    "RUN_EVALUATION": _run_evaluation,
}


def worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{threading.get_ident()}"


def run_one(job_types: set[str] | None = None, session_factory=SessionLocal) -> bool:
    """Claim and execute one job. Returns False when the queue is empty."""
    db = session_factory()
    try:
        jobs = JobService(db)
        job = jobs.claim_next(worker_id(), job_types)
        if job is None:
            return False
        job_id, job_type, payload = job.job_id, job.job_type, dict(job.payload or {})
        try:
            result = HANDLERS[job_type](db, payload)
            jobs.complete(job_id, result if isinstance(result, dict) else {"result": result})
            logger.info("Job %s %s completed", job_id, job_type)
        except Exception as exc:  # noqa: BLE001 - errors are stored on the job
            db.rollback()
            jobs.fail(job_id, f"{exc.__class__.__name__}: {exc}\n{traceback.format_exc(limit=6)}")
            logger.warning("Job %s %s failed: %s", job_id, job_type, exc)
        return True
    finally:
        db.close()


def drain(job_types: set[str] | None = None, max_jobs: int = 10_000) -> int:
    """Process jobs until the queue is empty (used by scripts and tests)."""
    processed = 0
    while processed < max_jobs and run_one(job_types):
        processed += 1
    return processed


class Worker(threading.Thread):
    """Polling worker; also schedules EXPIRE_SESSIONS periodically."""

    def __init__(self, poll_seconds: float = WORKER_POLL_SECONDS, job_types: set[str] | None = None):
        super().__init__(name="background-worker", daemon=True)
        self.poll_seconds = poll_seconds
        self.job_types = job_types
        self._stop_event = threading.Event()
        self._last_expiry = 0.0

    def stop(self) -> None:
        self._stop_event.set()

    def _schedule_expiry(self) -> None:
        now = time.monotonic()
        if now - self._last_expiry < SESSION_EXPIRY_INTERVAL_SECONDS:
            return
        self._last_expiry = now
        db = SessionLocal()
        try:
            JobService(db).enqueue("EXPIRE_SESSIONS", {}, dedup_key="expire-sessions")
            db.commit()
        except Exception:  # noqa: BLE001
            db.rollback()
        finally:
            db.close()

    def run(self) -> None:
        logger.info("Background worker started")
        while not self._stop_event.is_set():
            try:
                self._schedule_expiry()
                busy = run_one(self.job_types)
            except Exception:  # noqa: BLE001 - keep the worker alive
                logger.exception("Worker loop error")
                busy = False
            if not busy:
                self._stop_event.wait(self.poll_seconds)
        logger.info("Background worker stopped")
