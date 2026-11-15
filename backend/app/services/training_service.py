"""Experiment lifecycle: queue, background execution, progress tracking, persistence."""
from __future__ import annotations

import logging
import threading
import traceback

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from automl.config import SelectionConfig, TrainingConfig
from automl.evaluation import METRIC_INFO
from automl.model_selection import rank_models
from automl.reporting import build_report
from automl.training import run_experiment

from ..core.config import get_settings
from ..core.security import validate_id
from ..database import models as m
from ..database.session import SessionLocal
from . import dataset_service

log = logging.getLogger(__name__)
# One experiment at a time: concurrent training would distort timing and memory measurements.
_TRAINING_LOCK = threading.Lock()


def build_config(dataset: m.Dataset, request) -> TrainingConfig:
    """Merge the request with the configuration saved on the dataset."""
    settings = get_settings()
    data = request.model_dump()
    data["target"] = data.get("target") or dataset.selected_target
    if not data["target"]:
        raise HTTPException(422,
                            "No target column: send 'target' or select one on the dataset first.")
    if data.get("problem_type") is None and dataset.selected_target == data["target"]:
        data["problem_type"] = dataset.problem_type
    if data.get("exclude_columns") is None and dataset.excluded_columns is not None:
        data["exclude_columns"] = [c for c in dataset.excluded_columns if c != data["target"]]
    data["time_budget_seconds"] = min(data["time_budget_seconds"], settings.max_training_seconds)
    data["max_rows"] = min(data["max_rows"] or settings.max_training_rows, settings.max_training_rows)
    try:
        return TrainingConfig(**data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def create_experiment(db: Session, dataset: m.Dataset, config: TrainingConfig) -> m.Experiment:
    columns = {c["name"] for c in dataset.profile["columns"]}
    for label, cols in (("target", [config.target]), ("exclude_columns", config.exclude_columns or []),
                        ("time_column", [config.time_column] if config.time_column else [])):
        missing = [c for c in cols if c not in columns]
        if missing:
            raise HTTPException(422, f"{label}: unknown column(s) {missing}.")
    experiment = m.Experiment(dataset_id=dataset.id, status="queued", progress=0.0,
                              message="Waiting to start", config=config.model_dump())
    db.add(experiment)
    db.commit()
    return experiment


def get_experiment(db: Session, experiment_id: str) -> m.Experiment:
    experiment = db.get(m.Experiment, validate_id(experiment_id, "experiment"))
    if experiment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Experiment not found.")
    return experiment


def _store_runs(db: Session, experiment: m.Experiment, result: dict) -> None:
    for run in result["runs"]:
        row = m.ModelRun(id=run["run_id"], experiment_id=experiment.id, algorithm=run["algorithm"], name=run["name"],
                         tuned=run["tuned"], status=run["status"], error=run.get("error"), rank=run.get("rank"),
                         score=run.get("score"), hyperparameters=run.get("hyperparameters"),
                         benchmark=run.get("benchmark"), artifact=run.get("artifact"))
        db.add(row)
        for name, entry in ((run.get("cv") or {}).get("metrics") or {}).items():
            if name in METRIC_INFO and entry.get("mean") is not None:
                db.add(m.ModelMetric(run_id=row.id, split="cv", name=name, value=entry["mean"], std=entry["std"]))
        for name, value in (run.get("validation") or {}).items():
            if name in METRIC_INFO and isinstance(value, (int, float)):
                db.add(m.ModelMetric(run_id=row.id, split="validation", name=name, value=value))


def run_experiment_job(experiment_id: str) -> None:
    """Background job. Uses its own DB session and never raises."""
    settings = get_settings()
    db = SessionLocal()
    try:
        experiment = db.get(m.Experiment, experiment_id)
        if experiment is None:
            return
        with _TRAINING_LOCK:
            experiment.status, experiment.started_at, experiment.message = "running", m.utcnow(), "Loading dataset"
            db.commit()

            def progress(fraction: float, message: str) -> None:
                experiment.progress, experiment.message = round(float(fraction), 4), message[:300]
                db.commit()

            try:
                dataset = experiment.dataset
                df = dataset_service.load_dataframe(dataset)
                config = TrainingConfig(**experiment.config)
                result = run_experiment(
                    df, config, settings.experiments_dir / experiment.id, progress=progress,
                    suggested_exclusions=dataset.profile.get("suggested_exclusions"),
                    dataset_info={"dataset_id": dataset.id, "name": dataset.name,
                                  "file_size_bytes": dataset.file_size_bytes, "n_rows": dataset.n_rows,
                                  "n_columns": dataset.n_columns})
                experiment.results = result
                experiment.selected_run_id = result["selection"]["selected_run_id"]
                _store_runs(db, experiment, result)
                report_dir = settings.reports_dir / experiment.id
                report_dir.mkdir(parents=True, exist_ok=True)
                (report_dir / "report.md").write_text(
                    build_report(result, f"Benchmark report - {dataset.name}"), encoding="utf-8")
                experiment.status, experiment.progress = "completed", 1.0
                summary = result["summary"]
                experiment.message = (f"{summary['n_completed']} models trained, {summary['n_failed']} failed, "
                                      f"{summary['n_skipped']} skipped")
            except Exception as exc:
                db.rollback()
                log.error("Experiment %s failed: %s\n%s", experiment_id, exc, traceback.format_exc())
                detail = getattr(exc, "detail", None) or str(exc)
                experiment.status, experiment.error = "failed", f"{type(exc).__name__}: {detail}"[:2000]
                experiment.message = "Experiment failed"
            experiment.finished_at = m.utcnow()
            db.commit()
    finally:
        db.close()


def require_completed(experiment: m.Experiment) -> dict:
    if experiment.status != "completed" or not experiment.results:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Experiment is '{experiment.status}'; results are available once it is completed."
                            + (f" Error: {experiment.error}" if experiment.error else ""))
    return experiment.results


def rerank(db: Session, experiment: m.Experiment, selection: SelectionConfig, save: bool) -> dict:
    """Recompute the ranking with other weights. Uses stored CV / validation results only."""
    results = require_completed(experiment)
    ranking = rank_models(results["runs"], results["primary_metric"], selection.model_dump())
    if save:
        updated = dict(results)
        updated["selection"] = ranking
        ranks = {r["run_id"]: r for r in ranking["ranking"]}
        updated["runs"] = [{**run, "rank": ranks.get(run["run_id"], {}).get("rank"),
                            "score": ranks.get(run["run_id"], {}).get("score")} for run in results["runs"]]
        experiment.results = updated
        experiment.selected_run_id = ranking["selected_run_id"]
        for row in experiment.runs:
            row.rank = ranks.get(row.id, {}).get("rank")
            row.score = ranks.get(row.id, {}).get("score")
        db.commit()
    return ranking
