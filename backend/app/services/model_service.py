"""Model registry operations: register a selected run, list, activate, delete, explain."""
from __future__ import annotations

import json
import logging
import uuid
from functools import lru_cache

import joblib
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from automl.evaluation import METRIC_INFO
from automl.explainability import explain_model
from automl.registry import ModelRegistry, RegistryError
from automl.training import finalize_model, load_split_frames

from ..core.config import get_settings
from ..core.security import validate_id
from ..database import models as m
from . import dataset_service, training_service

log = logging.getLogger(__name__)


def registry() -> ModelRegistry:
    return ModelRegistry(get_settings().models_dir)


def get_model(db: Session, model_id: str) -> m.ModelVersion:
    model = db.get(m.ModelVersion, validate_id(model_id, "model"))
    if model is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found.")
    return model


def _find_run(results: dict, run_id: str) -> dict:
    run = next((r for r in results["runs"] if r["run_id"] == run_id), None)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found in this experiment.")
    if run["status"] != "completed":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run '{run['name']}' is {run['status']}: {run.get('error')}")
    return run


def register_from_experiment(db: Session, experiment: m.Experiment, request) -> tuple[m.ModelVersion, list[str]]:
    """Refit the chosen run, evaluate it once on the test set and store it as a new model version."""
    settings = get_settings()
    results = training_service.require_completed(experiment)
    run_id = request.run_id or experiment.selected_run_id
    if not run_id:
        raise HTTPException(status.HTTP_409_CONFLICT, "No model could be selected automatically; pass run_id.")
    run = _find_run(results, validate_id(run_id, "run"))
    dataset = experiment.dataset
    notes: list[str] = []
    selection = results["selection"]
    auto = run_id == selection["selected_run_id"]
    if auto:
        reason = selection["explanation"]["summary"]
    else:
        reason = (f"Manually selected by the user (automatic rank {run.get('rank', 'n/a')}). The automatic "
                  f"selection was: {selection['explanation']['summary']}")
    if experiment.test_evaluations:
        notes.append(f"The test set of this experiment has already been used for {experiment.test_evaluations} "
                     "final evaluation(s). Choosing between models by comparing their test results would turn "
                     "the test set into a validation set and make the reported test metrics optimistic.")

    threshold = request.decision_threshold
    cost_info = run["details"].get("cost_analysis") if run.get("details") else None
    if request.use_cost_optimal_threshold:
        if cost_info and cost_info.get("optimal_threshold"):
            threshold = cost_info["optimal_threshold"]["threshold"]
            notes.append(f"Decision threshold set to the validation cost-optimal value {threshold}.")
        else:
            notes.append("No cost-optimal threshold is available for this run; the default decision rule is used.")
    proba = bool((run.get("validation") or {}).get("probabilities_available"))
    binary = results.get("task") == "binary"
    if threshold is not None and not (binary and proba):
        notes.append("A decision threshold only applies to binary classifiers with probabilities; it was ignored.")
        threshold = None

    df = dataset_service.load_dataframe(dataset)
    try:
        final = finalize_model(df, results["resolved_config"], settings.experiments_dir / experiment.id, run,
                               request.refit_on_train_validation, threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Could not finalise the model: {exc}") from exc

    name = request.model_name or f"{dataset.name} - {results['target']}"
    version = (db.scalar(select(func.max(m.ModelVersion.version)).where(
        m.ModelVersion.dataset_id == dataset.id, m.ModelVersion.name == name)) or 0) + 1
    model_id = uuid.uuid4().hex
    resources = {**run["benchmark"], **final["sizes"], "fitted_on": final["fitted_on"],
                 "n_fit_samples": final["n_fit_samples"],
                 "note": "Timing and memory were measured on the training-split fit during benchmarking; "
                         "sizes are those of the stored pipeline."}
    test_results = {**final["test_results"], "n_test_samples": final["n_test_samples"],
                    "details": final["test_details"]}
    metadata = {
        "model_id": model_id, "dataset_id": dataset.id, "experiment_id": experiment.id, "run_id": run_id,
        "model_name": name, "model_version": version, "algorithm": run["algorithm"], "algorithm_name": run["name"],
        "problem_type": results["problem_type"], "target": results["target"], "classes": results["classes"],
        "positive_class": results["positive_class"], "decision_threshold": threshold,
        "feature_schema": final["feature_schema"], "preprocessing": run.get("preprocessing"),
        "hyperparameters": run["hyperparameters"], "resources": resources, "selection_reason": reason,
        "created_at": m.utcnow().isoformat(), "environment": results["environment"],
    }
    metrics = {"cross_validation": run["cv"], "validation": run["validation"], "test": test_results}
    try:
        saved = registry().save(dataset.id, model_id, final["pipeline"], metadata, json.loads(json.dumps(metrics)))
    except RegistryError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc

    model = m.ModelVersion(
        id=model_id, dataset_id=dataset.id, experiment_id=experiment.id, run_id=run_id, name=name, version=version,
        algorithm=run["algorithm"], algorithm_name=run["name"], problem_type=results["problem_type"],
        target=results["target"], classes=results["classes"], positive_class=results["positive_class"],
        decision_threshold=threshold if threshold is not None else (0.5 if (binary and proba) else None),
        probabilities_available=final["probabilities_available"],
        output_unit=results["resolved_config"].get("output_unit"),
        feature_schema=final["feature_schema"], preprocessing=run.get("preprocessing"),
        hyperparameters=run["hyperparameters"], cv_results=run["cv"], validation_results=run["validation"],
        test_results=test_results, resources=resources, selection_reason=reason, is_active=False,
        path=saved["path"], sha256=saved["sha256"], size_bytes=saved["size_bytes"])
    db.add(model)
    for metric_name, value in final["test_results"].items():
        if metric_name in METRIC_INFO and isinstance(value, (int, float)):
            db.add(m.ModelMetric(run_id=run_id, split="test", name=metric_name, value=value))
    experiment.test_evaluations = (experiment.test_evaluations or 0) + 1
    db.commit()
    if request.activate:
        set_active(db, model, True)
    log.info("Registered model %s (%s v%d) from experiment %s", model_id, name, version, experiment.id)
    return model, notes


def set_active(db: Session, model: m.ModelVersion, active: bool) -> m.ModelVersion:
    """At most one active model per dataset: activating one deactivates the others."""
    if active:
        for other in db.scalars(select(m.ModelVersion).where(
                m.ModelVersion.dataset_id == model.dataset_id, m.ModelVersion.is_active.is_(True))):
            other.is_active = False
    model.is_active = active
    db.commit()
    return model


def delete_model(db: Session, model: m.ModelVersion) -> dict:
    registry().delete(model.dataset_id, model.id)
    _load_cached.cache_clear()
    model_id = model.id
    db.delete(model)
    db.commit()
    return {"deleted": True, "model_id": model_id}


@lru_cache(maxsize=8)
def _load_cached(dataset_id: str, model_id: str, sha256: str):
    return registry().load(dataset_id, model_id, expected_sha256=sha256)


def load_pipeline(model: m.ModelVersion):
    try:
        return _load_cached(model.dataset_id, model.id, model.sha256)
    except RegistryError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc


def explain_run(db: Session, experiment: m.Experiment, run_id: str | None, with_shap: bool, refresh: bool) -> dict:
    """Explain a benchmarked run on validation data. Results are cached on disk."""
    settings = get_settings()
    results = training_service.require_completed(experiment)
    run = _find_run(results, validate_id(run_id or experiment.selected_run_id or "", "run"))
    workdir = settings.experiments_dir / experiment.id
    cache = workdir / f"explain_{run['run_id']}{'_shap' if with_shap else ''}.json"
    if cache.is_file() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    frames = load_split_frames(dataset_service.load_dataframe(experiment.dataset), results["resolved_config"], workdir)
    pipeline = joblib.load(workdir / run["artifact"])  # artifact written by this platform during training
    explanation = explain_model(pipeline, frames["X_val"], frames["y_val"], results["problem_type"],
                                results["primary_metric"], frames["positive_class"], with_shap=with_shap,
                                random_state=results["resolved_config"]["random_state"])
    explanation.update({"run_id": run["run_id"], "model": run["name"], "experiment_id": experiment.id,
                        "selected": run["run_id"] == experiment.selected_run_id,
                        "selection_explanation": results["selection"]["explanation"]})
    cache.write_text(json.dumps(explanation), encoding="utf-8")
    return explanation
