"""Process-wide cache of the active recommendation snapshot.

Online requests always read through one EngineContext, so every value used in
a request comes from the same pipeline run (no mixing of versions).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.models.pipeline_run import PipelineRun
from src.recommendation.catalog import Catalog
from src.recommendation.collaborative_filtering.mf import MFModel
from src.recommendation.config import RecommenderConfig
from src.recommendation.data.loaders import catalog_version, load_catalog


class EngineNotReadyError(RuntimeError):
    """No active pipeline run: run the offline pipeline first."""


@dataclass
class EngineContext:
    pipeline_run_id: int
    dataset_id: int
    model_run_id: int | None
    cfg: RecommenderConfig
    catalog: Catalog
    model: MFModel | None


class EngineCache:
    CHECK_INTERVAL_SECONDS = 3.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._context: EngineContext | None = None
        self._models: dict[int, MFModel] = {}
        self._checked_at = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._checked_at = 0.0
            if self._context is not None:
                self._context.catalog.version = ""

    def get(self, db: Session, *, required: bool = True) -> EngineContext | None:
        with self._lock:
            now = time.monotonic()
            ctx = self._context
            if ctx is not None and now - self._checked_at < self.CHECK_INTERVAL_SECONDS:
                return ctx
            run = db.execute(
                text("SELECT pipeline_run_id FROM ml.pipeline_runs WHERE is_active LIMIT 1")
            ).scalar()
            if run is None:
                self._context = None
                if required:
                    raise EngineNotReadyError(
                        "Recommendation engine is not initialised: no active pipeline run"
                    )
                return None
            if ctx is not None and ctx.pipeline_run_id == run and ctx.catalog.version == catalog_version(db, run):
                self._checked_at = now
                return ctx
            self._context = self._load(db, int(run))
            self._checked_at = now
            return self._context

    def _load(self, db: Session, pipeline_run_id: int) -> EngineContext:
        run = db.get(PipelineRun, pipeline_run_id)
        cfg = RecommenderConfig.from_dict(run.parameters)
        catalog = load_catalog(db, pipeline_run_id, cfg)
        model = self._models.get(pipeline_run_id)
        if model is None and run.model_run_id is not None:
            path = db.execute(
                text("SELECT artifact_path FROM ml.model_runs WHERE model_run_id = :m"),
                {"m": run.model_run_id},
            ).scalar()
            if path and Path(path).exists():
                model = MFModel.load(Path(path))
                self._models = {pipeline_run_id: model}
        return EngineContext(
            pipeline_run_id=pipeline_run_id,
            dataset_id=run.dataset_id,
            model_run_id=run.model_run_id,
            cfg=cfg,
            catalog=catalog,
            model=model,
        )


engine_cache = EngineCache()
