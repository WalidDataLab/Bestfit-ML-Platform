"""FastAPI application entry point.

Run from the project root:  uvicorn backend.app.main:app --reload
Swagger UI: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select

from automl import __version__

from .api import datasets, experiments, models, system
from .core.config import get_settings
from .core.logging_config import configure_logging
from .core.security import require_api_key
from .database import models as m
from .database.session import SessionLocal, init_db

log = logging.getLogger("automl.api")

DESCRIPTION = """
Automated model benchmarking, selection and deployment for **tabular** data.

Typical workflow: upload a dataset -> select the target -> start an experiment -> poll its progress ->
read the benchmark results -> register the selected model -> predict.

The test split is never used for model comparison, tuning or selection; it is evaluated once when a
model is registered.
"""


def _mark_interrupted_experiments() -> None:
    """Experiments that were running when the server stopped cannot be resumed."""
    with SessionLocal() as db:
        stale = db.scalars(select(m.Experiment).where(m.Experiment.status.in_(["queued", "running"]))).all()
        for experiment in stale:
            experiment.status = "failed"
            experiment.error = "The server was restarted while this experiment was in progress."
            experiment.message = "Interrupted"
        if stale:
            db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    get_settings().ensure_dirs()
    init_db()
    _mark_interrupted_experiments()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="BestFit ML Platform API", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=2048)  # large benchmark results compress well
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    protected = [Depends(require_api_key)]
    app.include_router(system.router)
    app.include_router(datasets.router, dependencies=protected)
    app.include_router(experiments.router, dependencies=protected)
    app.include_router(models.router, dependencies=protected)
    app.include_router(models.predict_router, dependencies=protected)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # pragma: no cover - last resort
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error. See the server log."})

    @app.get("/", include_in_schema=False)
    def root():
        return {"name": settings.app_name, "version": __version__, "docs": "/docs", "health": "/api/health"}

    return app


app = create_app()
