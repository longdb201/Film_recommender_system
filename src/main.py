import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm.exc import StaleDataError

from src.api.routers.admin import (
    admin_router,
    datasets_router,
    jobs_router,
    models_router,
    pipelines_router,
    simulations_router,
)
from src.api.routers.auth import router as auth_router
from src.api.routers.community import notifications_router, reviews_router
from src.api.routers.discovery import charts_router, collections_router, library_router
from src.api.routers.interactions import router as interactions_router
from src.api.routers.movies import genres_router, router as movies_router
from src.api.routers.recommendations import router as recommendations_router, sessions_router
from src.api.routers.users import router as users_router
from src.core import config
from src.services.engine_context import EngineNotReadyError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = None
    if config.RUN_EMBEDDED_WORKER:
        from src.workers.background import Worker

        worker = Worker()
        worker.start()
    yield
    if worker is not None:
        worker.stop()


app = FastAPI(
    title="Movie Recommendation System",
    description="Two-Pool Session-aware Hybrid Recommendation (MovieLens 1M)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(EngineNotReadyError)
async def engine_not_ready(_: Request, exc: EngineNotReadyError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(StaleDataError)
async def stale_session(_: Request, exc: StaleDataError):
    return JSONResponse(status_code=409, content={"detail": "Session was updated concurrently; retry"})


@app.get("/api/v1/health", tags=["Health"])
def health():
    return {"status": "ok"}


API = "/api/v1"
app.include_router(auth_router, prefix=f"{API}/auth", tags=["Authentication"])
app.include_router(users_router, prefix=f"{API}/users", tags=["Users"])
app.include_router(movies_router, prefix=f"{API}/movies", tags=["Movies"])
app.include_router(genres_router, prefix=f"{API}/genres", tags=["Movies"])
app.include_router(interactions_router, prefix=f"{API}/interactions", tags=["Interactions"])
app.include_router(recommendations_router, prefix=f"{API}/recommendations", tags=["Recommendations"])
app.include_router(sessions_router, prefix=f"{API}/sessions", tags=["Recommendations"])
app.include_router(simulations_router, prefix=f"{API}/simulations", tags=["Simulation"])
app.include_router(models_router, prefix=f"{API}/models", tags=["Model management"])
app.include_router(pipelines_router, prefix=f"{API}/pipelines", tags=["Model management"])
app.include_router(datasets_router, prefix=f"{API}/datasets", tags=["Model management"])
app.include_router(jobs_router, prefix=f"{API}/jobs", tags=["Model management"])
app.include_router(charts_router, prefix=f"{API}/charts", tags=["Discovery"])
app.include_router(collections_router, prefix=f"{API}/collections", tags=["Discovery"])
# Reviews first: /me/reviews must win over the generic /me/{kind} list route.
app.include_router(reviews_router, prefix=API, tags=["Reviews"])
app.include_router(library_router, prefix=f"{API}/me", tags=["Library"])
app.include_router(notifications_router, prefix=f"{API}/notifications", tags=["Notifications"])
app.include_router(admin_router, prefix=f"{API}/admin", tags=["Administration"])
