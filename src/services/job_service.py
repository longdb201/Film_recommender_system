"""Durable background job queue stored in app.background_jobs."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from src.models.recommendation import BackgroundJob

JOB_TYPES = {
    "REFRESH_USER",          # fold-in + regenerate a user's profile and pools
    "REFRESH_MOVIE",         # new movie: content similarities + quality row
    "REFRESH_MOVIE_STATS",   # recompute quality statistics of some movies
    "EXPIRE_SESSIONS",       # mark idle real-time sessions as EXPIRED
    "RUN_PIPELINE",          # full offline pipeline (retrain SVD, regenerate pools)
    "RUN_SIMULATION",        # execute a simulation run
    "RUN_EVALUATION",        # offline evaluation M1-M4
}


class JobService:
    def __init__(self, db: Session):
        self.db = db

    def enqueue(
        self,
        job_type: str,
        payload: dict | None = None,
        *,
        dedup_key: str | None = None,
        run_after: datetime | None = None,
        max_attempts: int = 3,
    ) -> int | None:
        """Insert a job; a PENDING job with the same dedup_key absorbs duplicates."""
        if job_type not in JOB_TYPES:
            raise ValueError(f"Unknown job type {job_type}")
        job_id = self.db.execute(
            text(
                """
                INSERT INTO app.background_jobs (job_type, payload, dedup_key, run_after, max_attempts)
                VALUES (:t, CAST(:p AS jsonb), :k, COALESCE(:ra, NOW()), :m)
                ON CONFLICT (job_type, dedup_key) WHERE dedup_key IS NOT NULL AND status = 'PENDING'
                DO NOTHING
                RETURNING job_id
                """
            ),
            {"t": job_type, "p": json.dumps(payload or {}), "k": dedup_key, "ra": run_after, "m": max_attempts},
        ).scalar()
        if job_id is None and dedup_key is not None:
            job_id = self.db.execute(
                text("SELECT job_id FROM app.background_jobs WHERE job_type = :t AND dedup_key = :k "
                     "AND status = 'PENDING'"),
                {"t": job_type, "k": dedup_key},
            ).scalar()
        return job_id

    def claim_next(self, worker_id: str, job_types: set[str] | None = None) -> BackgroundJob | None:
        types = sorted(job_types or JOB_TYPES)
        job = self.db.scalar(
            select(BackgroundJob)
            # Compare with the database clock: run_after is set by the database, and the
            # application host clock may drift from it (e.g. Docker / WSL2 VM).
            .where(BackgroundJob.status == "PENDING", BackgroundJob.run_after <= func.now(),
                   BackgroundJob.job_type.in_(types))
            .order_by(BackgroundJob.job_id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if job is None:
            self.db.rollback()
            return None
        job.status = "RUNNING"
        job.attempts += 1
        job.locked_by = worker_id
        job.started_at = datetime.now(timezone.utc)
        self.db.commit()
        return job

    def complete(self, job_id: int, result: dict | None = None) -> None:
        job = self.db.get(BackgroundJob, job_id)
        job.status = "COMPLETED"
        job.result = result or {}
        job.error_message = None
        job.completed_at = datetime.now(timezone.utc)
        self.db.commit()

    def fail(self, job_id: int, error: str) -> None:
        job = self.db.get(BackgroundJob, job_id)
        job.error_message = error[:4000]
        if job.attempts < job.max_attempts:
            job.status = "PENDING"  # retry with exponential backoff
            job.run_after = func.now() + timedelta(seconds=5 * 2 ** job.attempts)
        else:
            job.status = "FAILED"
            job.completed_at = datetime.now(timezone.utc)
        self.db.commit()

    def get(self, job_id: int) -> BackgroundJob | None:
        return self.db.get(BackgroundJob, job_id)

    def list(self, *, status: str | None = None, job_type: str | None = None, limit: int = 50) -> list[BackgroundJob]:
        stmt = select(BackgroundJob)
        if status:
            stmt = stmt.where(BackgroundJob.status == status)
        if job_type:
            stmt = stmt.where(BackgroundJob.job_type == job_type)
        return list(self.db.scalars(stmt.order_by(BackgroundJob.job_id.desc()).limit(limit)))
