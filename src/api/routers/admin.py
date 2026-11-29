"""Administrative APIs: simulation, model management, pipelines, evaluation, jobs."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from src.api.dependencies.auth import require_admin
from src.models.account import Account
from src.core.database import get_db
from src.models.pipeline_run import PipelineRun
from src.recommendation.pipeline.offline import activate_pipeline
from src.schemas.api import (
    AccountPatch,
    FeaturedIn,
    ModerationIn,
    EvaluationCreate,
    JobOut,
    MetricsIn,
    ModelRunCreate,
    ModelRunOut,
    PipelineCreate,
    PipelineRunOut,
    SimulationCreate,
    SimulationOut,
)
from src.services.admin_service import AccountAdminService, AdminError, StatsService
from src.services.engine_context import engine_cache
from src.services.job_service import JobService
from src.services.library_service import LibraryError, LibraryService
from src.services.model_run_service import ModelRunService
from src.services.review_service import ReviewError, ReviewService
from src.services.simulation_service import SimulationService

simulations_router = APIRouter(dependencies=[Depends(require_admin)])
models_router = APIRouter(dependencies=[Depends(require_admin)])
pipelines_router = APIRouter(dependencies=[Depends(require_admin)])
jobs_router = APIRouter(dependencies=[Depends(require_admin)])
datasets_router = APIRouter(dependencies=[Depends(require_admin)])


def _not_found(what: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"{what} not found")


# ------------------------------------------------------------- simulation
@simulations_router.post("", response_model=SimulationOut, status_code=status.HTTP_201_CREATED)
def create_simulation(request: SimulationCreate, db: Session = Depends(get_db)):
    return SimulationService(db).create_run(
        scenario_type=request.scenario_type, requested_count=request.requested_count,
        parameters=request.parameters,
    )


@simulations_router.post("/{simulation_run_id}/start")
def start_simulation(simulation_run_id: int, db: Session = Depends(get_db)):
    """Queue the run; a background worker executes it (track with GET)."""
    run = SimulationService(db).get_run(simulation_run_id)
    if run is None:
        raise _not_found("Simulation run")
    if run.status != "PENDING":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only PENDING runs can be started")
    job_id = JobService(db).enqueue("RUN_SIMULATION", {"simulation_run_id": simulation_run_id},
                                    dedup_key=f"simulation:{simulation_run_id}")
    db.commit()
    return {"simulation_run_id": simulation_run_id, "job_id": job_id, "status": "QUEUED"}


@simulations_router.get("", response_model=list[SimulationOut])
def list_simulations(db: Session = Depends(get_db), status_filter: str | None = Query(None, alias="status"),
                     scenario_type: str | None = None, limit: int = Query(50, ge=1, le=200)):
    return SimulationService(db).list_runs(status=status_filter, scenario_type=scenario_type, limit=limit)


@simulations_router.get("/{simulation_run_id}", response_model=SimulationOut)
def get_simulation(simulation_run_id: int, db: Session = Depends(get_db)):
    run = SimulationService(db).get_run(simulation_run_id)
    if run is None:
        raise _not_found("Simulation run")
    return run


@simulations_router.get("/{simulation_run_id}/interactions")
def simulation_interactions(simulation_run_id: int, db: Session = Depends(get_db),
                            offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=2000)):
    rows = SimulationService(db).get_run_interactions(simulation_run_id, offset=offset, limit=limit)
    return [{"interaction_id": r.interaction_id, "user_id": r.user_id, "movie_id": r.movie_id,
             "event_type": r.event_type, "rating": None if r.rating is None else float(r.rating),
             "occurred_at": r.occurred_at} for r in rows]


# -------------------------------------------------------- model management
@models_router.get("/runs", response_model=list[ModelRunOut])
def list_model_runs(db: Session = Depends(get_db), model_name: str | None = None,
                    status_filter: str | None = Query(None, alias="status"), limit: int = Query(50, ge=1, le=200)):
    return ModelRunService(db).list_runs(model_name=model_name, status=status_filter, limit=limit)


@models_router.post("/runs", response_model=ModelRunOut, status_code=status.HTTP_201_CREATED)
def create_model_run(request: ModelRunCreate, db: Session = Depends(get_db)):
    try:
        return ModelRunService(db).create_run(**request.model_dump())
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


@models_router.get("/runs/{model_run_id}", response_model=ModelRunOut)
def get_model_run(model_run_id: int, db: Session = Depends(get_db)):
    run = ModelRunService(db).get_run(model_run_id)
    if run is None:
        raise _not_found("Model run")
    return run


@models_router.post("/runs/{model_run_id}/start", response_model=ModelRunOut)
def start_model_run(model_run_id: int, db: Session = Depends(get_db)):
    try:
        return ModelRunService(db).start_run(model_run_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@models_router.post("/runs/{model_run_id}/metrics", response_model=ModelRunOut)
def save_metrics(model_run_id: int, request: MetricsIn, db: Session = Depends(get_db)):
    service = ModelRunService(db)
    try:
        if request.complete:
            return service.complete_run(model_run_id, request.metrics)
        return service.update_metrics(model_run_id, request.metrics)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@models_router.get("/experiments")
def list_parameter_studies(db: Session = Depends(get_db), limit: int = Query(20, ge=1, le=100)):
    """Parameter studies (evidence for every recommender parameter), newest first."""
    rows = db.execute(text(
        """
        SELECT model_run_id AS study_id, model_version, status, created_at, completed_at,
               metrics -> 'summary' AS summary, artifact_path IS NOT NULL AS has_report
        FROM ml.model_runs WHERE model_name = 'parameter_study'
        ORDER BY model_run_id DESC LIMIT :l
        """), {"l": limit}).all()
    return [dict(r._mapping) for r in rows]


@models_router.get("/experiments/{study}")
def get_parameter_study(study: str, db: Session = Depends(get_db)):
    """Full report of one study (``latest`` = newest completed study)."""
    import json
    from pathlib import Path

    if study == "latest":
        row = db.execute(text("SELECT model_run_id, artifact_path FROM ml.model_runs WHERE model_name = "
                              "'parameter_study' AND status = 'COMPLETED' ORDER BY model_run_id DESC LIMIT 1")).first()
    elif study.isdigit():
        row = db.execute(text("SELECT model_run_id, artifact_path FROM ml.model_runs WHERE model_name = "
                              "'parameter_study' AND model_run_id = :m"), {"m": int(study)}).first()
    else:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Use a study id or 'latest'")
    if row is None or not row.artifact_path or not Path(row.artifact_path).exists():
        raise _not_found("Parameter study")
    report = json.loads(Path(row.artifact_path).read_text(encoding="utf-8"))
    report["study_id"] = row.model_run_id
    return report


@models_router.post("/evaluations", status_code=status.HTTP_202_ACCEPTED)
def run_evaluation(request: EvaluationCreate, db: Session = Depends(get_db)):
    """Queue an offline evaluation of M1-M4; metrics are stored as a model run."""
    job_id = JobService(db).enqueue("RUN_EVALUATION", request.model_dump(), max_attempts=1)
    db.commit()
    return {"job_id": job_id, "status": "QUEUED"}


# --------------------------------------------------------------- pipelines
@pipelines_router.get("", response_model=list[PipelineRunOut])
def list_pipelines(db: Session = Depends(get_db), limit: int = Query(20, ge=1, le=100)):
    return list(db.scalars(select(PipelineRun).order_by(PipelineRun.pipeline_run_id.desc()).limit(limit)))


@pipelines_router.get("/active", response_model=PipelineRunOut)
def active_pipeline(db: Session = Depends(get_db)):
    run = db.scalar(select(PipelineRun).where(PipelineRun.is_active))
    if run is None:
        raise _not_found("Active pipeline run")
    return run


@pipelines_router.post("", status_code=status.HTTP_202_ACCEPTED)
def start_pipeline(request: PipelineCreate, db: Session = Depends(get_db)):
    """Queue a full offline run (retrain SVD + regenerate all pools)."""
    job_id = JobService(db).enqueue("RUN_PIPELINE", request.model_dump(), dedup_key="pipeline", max_attempts=1)
    db.commit()
    return {"job_id": job_id, "status": "QUEUED"}


@pipelines_router.post("/{pipeline_run_id}/activate", response_model=PipelineRunOut)
def activate(pipeline_run_id: int, db: Session = Depends(get_db)):
    try:
        activate_pipeline(db, pipeline_run_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    engine_cache.invalidate()
    return db.get(PipelineRun, pipeline_run_id)


# -------------------------------------------------------------------- jobs
@jobs_router.get("", response_model=list[JobOut])
def list_jobs(db: Session = Depends(get_db), status_filter: str | None = Query(None, alias="status"),
              job_type: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return JobService(db).list(status=status_filter, job_type=job_type, limit=limit)


@jobs_router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = JobService(db).get(job_id)
    if job is None:
        raise _not_found("Job")
    return job


# ---------------------------------------------------------------- datasets
@datasets_router.get("")
def list_datasets(db: Session = Depends(get_db)):
    rows = db.execute(text(
        """
        SELECT d.dataset_id, d.version_name, d.source_name, d.split_strategy, d.created_at,
               d.split_config -> 'counts' AS counts
        FROM ml.dataset_versions d ORDER BY d.dataset_id DESC
        """
    )).all()
    return [dict(r._mapping) for r in rows]


# ----------------------------------------------------- admin console (product)
admin_router = APIRouter(dependencies=[Depends(require_admin)])


@admin_router.get("/stats")
def dashboard(days: int = Query(30, ge=1, le=365), db: Session = Depends(get_db)):
    """Dashboard: activity, recommendation performance, searches, retention."""
    return StatsService(db).dashboard(days)


@admin_router.get("/accounts")
def list_accounts(db: Session = Depends(get_db), q: str | None = Query(None, max_length=100),
                  role: str | None = Query(None, pattern="^(USER|ADMIN)$"), active: bool | None = None,
                  offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    return AccountAdminService(db).list(q=q, role=role, active=active, offset=offset, limit=limit)


@admin_router.patch("/accounts/{account_id}")
def update_account(account_id: int, request: AccountPatch, db: Session = Depends(get_db),
                   admin: Account = Depends(require_admin)):
    try:
        return AccountAdminService(db).update(admin, account_id, **request.model_dump(exclude_unset=True))
    except AdminError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


@admin_router.get("/reviews")
def list_reviews(db: Session = Depends(get_db), status_filter: str | None = Query(None, alias="status"),
                 reported: bool = False, q: str | None = Query(None, max_length=100),
                 offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    return ReviewService(db).admin_list(status=status_filter, reported_only=reported, q=q, offset=offset, limit=limit)


@admin_router.patch("/reviews/{review_id}")
def moderate_review(review_id: int, request: ModerationIn, db: Session = Depends(get_db)):
    try:
        review = ReviewService(db).moderate(review_id, request.status, request.note)
    except ReviewError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    return {"review_id": review.review_id, "status": review.status}


@admin_router.delete("/reviews/{review_id}")
def delete_review(review_id: int, db: Session = Depends(get_db)):
    return {"deleted": ReviewService(db).admin_delete(review_id)}


@admin_router.patch("/collections/{collection_id}")
def feature_collection(collection_id: int, request: FeaturedIn, db: Session = Depends(get_db)):
    try:
        item = LibraryService(db).set_featured(collection_id, request.is_featured)
    except LibraryError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    return {"collection_id": item.collection_id, "is_featured": item.is_featured, "is_public": item.is_public}


@admin_router.get("/collections")
def list_public_collections(db: Session = Depends(get_db)):
    rows = db.execute(text(
        """
        SELECT c.collection_id, c.name, c.description, c.is_featured, c.updated_at,
               COALESCE(u.display_name, 'Người dùng ' || u.user_id) AS owner,
               (SELECT COUNT(*) FROM app.collection_items ci WHERE ci.collection_id = c.collection_id) AS size
        FROM app.collections c JOIN core.users u ON u.user_id = c.owner_user_id
        WHERE c.kind = 'CUSTOM' AND c.is_public ORDER BY c.is_featured DESC, c.updated_at DESC LIMIT 200
        """)).all()
    return [dict(r._mapping) for r in rows]
