"""Input validation and prediction with registered models."""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from automl.evaluation import classifier_scores, predict_with_threshold
from automl.utils import to_jsonable

from ..database import models as m
from . import model_service

CLASSIFICATION_CAVEAT = (
    "Probabilities are model estimates, not guarantees. They are only meaningful if the model is well "
    "calibrated and new data resembles the training data. Do not use them as the sole basis for decisions "
    "about people.")
NO_PROBA_CAVEAT = ("This model does not provide calibrated probabilities, so only the predicted class is "
                   "returned. A prediction is an estimate, not a guarantee.")
REGRESSION_CAVEAT = "The predicted value is a point estimate with uncertainty; typical error sizes are in the model's test metrics."


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def build_frame(schema: list[dict], records: list[dict], strict: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Validate records against the model's feature schema and return a typed DataFrame."""
    expected = [f["name"] for f in schema]
    errors, warnings = [], []
    rows = []
    unexpected_seen: set[str] = set()
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"record {i}: must be an object of feature -> value")
            continue
        missing = [name for name in expected if name not in record]
        if missing:
            errors.append(f"record {i}: missing required feature(s) {missing}")
        unexpected_seen.update(k for k in record if k not in expected)
        row = {}
        for feature in schema:
            name = feature["name"]
            value = record.get(name)
            if _is_missing(value):
                row[name] = np.nan
                continue
            if feature["kind"] == "numeric":
                if isinstance(value, bool):
                    value = float(value)
                try:
                    row[name] = float(value)
                except (TypeError, ValueError):
                    errors.append(f"record {i}: feature '{name}' must be numeric, got {value!r}")
                    row[name] = np.nan
            else:
                row[name] = value
        rows.append(row)
        if len(errors) > 25:
            break
    if unexpected_seen:
        message = f"Unexpected feature(s) not used by the model: {sorted(unexpected_seen)}"
        if strict:
            errors.append(message)
        else:
            warnings.append(message + " (ignored).")
    if errors:
        raise HTTPException(422,
                            {"message": "Input validation failed.", "errors": errors[:25], "expected_features": expected})
    frame = pd.DataFrame(rows, columns=expected)
    for feature in schema:
        name = feature["name"]
        if feature["kind"] == "numeric":
            frame[name] = frame[name].astype(float)
        else:
            frame[name] = frame[name].astype(object)
            if not feature.get("categories_truncated"):
                known = set(feature.get("categories") or [])
                from automl.utils import normalise_label
                seen = {normalise_label(v) for v in frame[name].dropna().unique()}
                unseen = sorted(str(v) for v in seen - known)
                if unseen:
                    warnings.append(f"Feature '{name}' has categories not seen in training {unseen[:5]}; "
                                    "they are encoded as 'unknown' (all zeros).")
        n_missing = int(frame[name].isna().sum())
        if n_missing:
            warnings.append(f"Feature '{name}' is missing in {n_missing} record(s); the training imputation value is used.")
    return frame, warnings


def predict_frame(model: m.ModelVersion, frame: pd.DataFrame) -> list[dict]:
    pipeline = model_service.load_pipeline(model)
    if model.problem_type == "regression":
        values = np.asarray(pipeline.predict(frame), dtype=float)
        return [{"prediction": to_jsonable(v), "unit": model.output_unit} for v in values]
    scores = classifier_scores(pipeline, frame)
    classes, proba = scores["classes"], scores["proba"]
    binary_thr = (len(classes) == 2 and proba is not None and model.decision_threshold is not None
                  and model.positive_class in classes)
    if binary_thr:
        labels = predict_with_threshold(scores, model.positive_class, model.decision_threshold)
    else:
        labels = np.asarray(pipeline.predict(frame)).astype(str)
    out = []
    for i, label in enumerate(labels):
        item = {"predicted_class": str(label), "probabilities": None, "confidence": None}
        if proba is not None:
            item["probabilities"] = {c: round(float(p), 6) for c, p in zip(classes, proba[i])}
            item["confidence"] = round(float(proba[i][classes.index(str(label))]), 6)
        out.append(item)
    return out


def run_prediction(db: Session, model: m.ModelVersion, frame: pd.DataFrame, warnings: list[str], kind: str,
                   log_payload: dict | None = None) -> dict:
    if not model.is_active:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "This model is not active. Activate it (POST /api/models/{model_id}/activate) before predicting.")
    start = time.perf_counter()
    try:
        predictions = predict_frame(model, frame)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Prediction failed: {type(exc).__name__}: {exc}") from exc
    latency = (time.perf_counter() - start) * 1000
    if model.problem_type == "classification":
        caveat = CLASSIFICATION_CAVEAT if model.probabilities_available else NO_PROBA_CAVEAT
    else:
        caveat = REGRESSION_CAVEAT
    db.add(m.PredictionLog(model_id=model.id, kind=kind, n_records=len(predictions), latency_ms=round(latency, 3),
                           request_summary=to_jsonable(log_payload) if log_payload else None,
                           response_summary=predictions[0] if kind == "single" and predictions else None))
    db.commit()
    binary_proba = (model.problem_type == "classification" and model.classes and len(model.classes) == 2
                    and model.probabilities_available)
    return {
        "model_id": model.id, "model_name": model.name, "model_version": model.version,
        "algorithm": model.algorithm_name or model.algorithm, "problem_type": model.problem_type,
        "target": model.target, "n_records": len(predictions), "predictions": predictions, "warnings": warnings,
        "decision_threshold": model.decision_threshold if binary_proba else None,
        "positive_class": model.positive_class, "output_unit": model.output_unit,
        "caveat": caveat, "latency_ms": round(latency, 3),
    }
