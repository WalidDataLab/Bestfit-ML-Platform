"""Experiment progress, results, ranking and model selection endpoints."""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..database import models as m
from ..database.session import get_db
from ..schemas.common import ExperimentOut, ModelDetail, RerankRequest, SelectModelRequest
from ..services import model_service, training_service

router = APIRouter(prefix="/api/experiments", tags=["Training"])


@router.get("", response_model=List[ExperimentOut], summary="List experiments")
def list_experiments(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    return db.scalars(select(m.Experiment).order_by(m.Experiment.created_at.desc()).limit(limit)).all()


@router.get("/{experiment_id}", response_model=ExperimentOut, summary="Experiment status and progress")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    return training_service.get_experiment(db, experiment_id)


@router.get("/{experiment_id}/results", summary="Full benchmark results")
def experiment_results(experiment_id: str,
                       include_details: bool = Query(True, description="Include curves / plot points per model."),
                       db: Session = Depends(get_db)):
    experiment = training_service.get_experiment(db, experiment_id)
    results = training_service.require_completed(experiment)
    if not include_details:
        results = {**results, "runs": [{k: v for k, v in r.items() if k != "details"} for r in results["runs"]]}
    return {"experiment_id": experiment.id, "dataset_id": experiment.dataset_id, "status": experiment.status,
            "test_evaluations": experiment.test_evaluations, **results}


@router.get("/{experiment_id}/report", response_class=PlainTextResponse, summary="Markdown benchmark report")
def experiment_report(experiment_id: str, db: Session = Depends(get_db)):
    experiment = training_service.get_experiment(db, experiment_id)
    training_service.require_completed(experiment)
    path = get_settings().reports_dir / experiment.id / "report.md"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found.")
    return path.read_text(encoding="utf-8")


@router.post("/{experiment_id}/rerank", summary="Re-rank models with other weights (no retraining, no test data)")
def rerank(experiment_id: str, body: RerankRequest, db: Session = Depends(get_db)):
    experiment = training_service.get_experiment(db, experiment_id)
    selection = body.model_dump(exclude={"save"})
    from automl.config import SelectionConfig
    return training_service.rerank(db, experiment, SelectionConfig(**selection), body.save)


@router.get("/{experiment_id}/explain", summary="Explainability for one benchmarked model")
def explain(experiment_id: str, run_id: Optional[str] = Query(None, description="Defaults to the selected run."),
            shap: bool = Query(False, description="Also compute SHAP values (optional dependency)."),
            refresh: bool = False, db: Session = Depends(get_db)):
    experiment = training_service.get_experiment(db, experiment_id)
    return model_service.explain_run(db, experiment, run_id, shap, refresh)


@router.post("/{experiment_id}/select-model", status_code=status.HTTP_201_CREATED,
             summary="Register a model: final test evaluation + save to the registry")
def select_model(experiment_id: str, body: SelectModelRequest, db: Session = Depends(get_db)):
    experiment = training_service.get_experiment(db, experiment_id)
    model, notes = model_service.register_from_experiment(db, experiment, body)
    return {"model": ModelDetail.model_validate(model).model_dump(mode="json"), "notes": notes}
