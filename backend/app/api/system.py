"""Health, statistics and reference information."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from automl import __version__
from automl.benchmarking import environment_info
from automl.classification import CLASSIFIERS
from automl.config import CLASSIFICATION_OBJECTIVES, EXAMPLE_WEIGHTS, REGRESSION_OBJECTIVES
from automl.evaluation import metric_catalogue
from automl.problem_detection import LEAKAGE_EXPLANATION
from automl.regression import REGRESSORS

from ..core.config import get_settings
from ..database import models as m
from ..database.session import get_db

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", summary="Liveness probe")
def health():
    return {"status": "ok", "version": __version__}


@router.get("/stats", summary="Counts for the home dashboard")
def stats(db: Session = Depends(get_db)):
    count = lambda model, *where: db.scalar(select(func.count()).select_from(model).where(*where)) or 0  # noqa: E731
    recent = db.scalars(select(m.Experiment).order_by(m.Experiment.created_at.desc()).limit(10)).all()
    return {
        "datasets": count(m.Dataset), "experiments": count(m.Experiment),
        "trained_models": count(m.ModelRun, m.ModelRun.status == "completed"),
        "registered_models": count(m.ModelVersion),
        "active_models": count(m.ModelVersion, m.ModelVersion.is_active.is_(True)),
        "predictions": db.scalar(select(func.coalesce(func.sum(m.PredictionLog.n_records), 0))) or 0,
        "recent_experiments": [{
            "id": e.id, "dataset_id": e.dataset_id, "dataset_name": e.dataset.name if e.dataset else None,
            "status": e.status, "progress": e.progress, "message": e.message,
            "target": (e.config or {}).get("target"), "created_at": e.created_at.isoformat() if e.created_at else None,
        } for e in recent],
    }


@router.get("/system/info", summary="Hardware / software environment and limits")
def system_info():
    settings = get_settings()
    return {"environment": environment_info(),
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_training_seconds": settings.max_training_seconds,
                       "max_training_rows": settings.max_training_rows, "max_batch_rows": settings.max_batch_rows},
            "authentication": "X-API-Key header required" if settings.api_key else "disabled"}


@router.get("/algorithms", summary="Available algorithms, objectives and metric definitions")
def algorithms():
    def describe(registry):
        return [{"key": s.key, "name": s.name, "family": s.family, "needs_scaling": s.needs_scaling,
                 "tunable": bool(s.param_grid), "search_space": s.param_grid, "note": s.note}
                for s in registry.values()]
    return {"classification": describe(CLASSIFIERS), "regression": describe(REGRESSORS),
            "objectives": {"classification": CLASSIFICATION_OBJECTIVES, "regression": REGRESSION_OBJECTIVES},
            "metrics": metric_catalogue(), "example_weights": EXAMPLE_WEIGHTS,
            "leakage_explanation": LEAKAGE_EXPLANATION}
