"""Model registry and prediction endpoints."""
from __future__ import annotations

import io
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from automl.data_io import DatasetReadError, read_dataset

from ..core.config import get_settings
from ..core.security import validate_id
from ..database import models as m
from ..database.session import get_db
from ..schemas.common import ModelDetail, ModelOut, PredictionOut, PredictRequest
from ..services import dataset_service, model_service, prediction_service

router = APIRouter(prefix="/api/models", tags=["Model registry"])
predict_router = APIRouter(prefix="/api/models", tags=["Predictions"])


@router.get("", response_model=List[ModelOut], summary="List registered models")
def list_models(dataset_id: Optional[str] = None, active_only: bool = False, db: Session = Depends(get_db)):
    query = select(m.ModelVersion).order_by(m.ModelVersion.created_at.desc())
    if dataset_id:
        query = query.where(m.ModelVersion.dataset_id == validate_id(dataset_id, "dataset"))
    if active_only:
        query = query.where(m.ModelVersion.is_active.is_(True))
    return db.scalars(query).all()


@router.get("/{model_id}", response_model=ModelDetail, summary="Model metadata, metrics and feature schema")
def get_model(model_id: str, db: Session = Depends(get_db)):
    return model_service.get_model(db, model_id)


@router.post("/{model_id}/activate", response_model=ModelOut, summary="Activate (deploy) a model")
def activate(model_id: str, db: Session = Depends(get_db)):
    return model_service.set_active(db, model_service.get_model(db, model_id), True)


@router.post("/{model_id}/deactivate", response_model=ModelOut, summary="Deactivate a model")
def deactivate(model_id: str, db: Session = Depends(get_db)):
    return model_service.set_active(db, model_service.get_model(db, model_id), False)


@router.delete("/{model_id}", summary="Delete a model (requires confirm=true)")
def delete_model(model_id: str, confirm: bool = Query(False, description="Must be true to delete."),
                 db: Session = Depends(get_db)):
    model = model_service.get_model(db, model_id)
    if not confirm:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Deleting '{model.name}' v{model.version} is permanent. Repeat with confirm=true.")
    return model_service.delete_model(db, model)


@predict_router.post("/{model_id}/predict", response_model=PredictionOut, summary="Predict one or several records")
def predict(model_id: str, body: PredictRequest, db: Session = Depends(get_db)):
    model = model_service.get_model(db, model_id)
    records = [body.record] if body.record is not None else body.records
    if len(records) > get_settings().max_batch_rows:
        raise HTTPException(413, "Too many records in one request.")
    frame, warnings = prediction_service.build_frame(model.feature_schema, records, body.strict)
    kind = "single" if len(records) == 1 else "batch"
    return prediction_service.run_prediction(db, model, frame, warnings, kind,
                                             {"record": records[0]} if kind == "single" else {"n": len(records)})


@predict_router.post("/{model_id}/predict-batch", summary="Batch prediction from a CSV / XLSX file",
                     responses={200: {"content": {"text/csv": {}}}})
def predict_batch(model_id: str, file: UploadFile = File(...),
                  output: str = Query("json", pattern="^(json|csv)$", description="json or csv"),
                  db: Session = Depends(get_db)):
    model = model_service.get_model(db, model_id)
    tmp_path, filename, _ = dataset_service.save_upload_to_temp(file)
    try:
        try:
            df, _ = read_dataset(tmp_path)
        except DatasetReadError as exc:
            raise HTTPException(422, f"The file could not be read: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)   # batch inputs are not kept
    if len(df) > get_settings().max_batch_rows:
        raise HTTPException(413,
                            f"Batch has {len(df)} rows; the limit is {get_settings().max_batch_rows}.")
    expected = [f["name"] for f in model.feature_schema]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise HTTPException(422,
                            {"message": "The file is missing required feature columns.", "missing": missing,
                             "expected_features": expected})
    records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    frame, warnings = prediction_service.build_frame(model.feature_schema, records, strict=False)
    result = prediction_service.run_prediction(db, model, frame, warnings, "batch", {"file": filename, "n": len(df)})
    if output == "json":
        return result
    out = df.copy()
    if model.problem_type == "classification":
        out[f"predicted_{model.target}"] = [p["predicted_class"] for p in result["predictions"]]
        if result["predictions"] and result["predictions"][0]["probabilities"]:
            for cls in model.classes:
                out[f"probability_{cls}"] = [p["probabilities"][cls] for p in result["predictions"]]
    else:
        out[f"predicted_{model.target}"] = [p["prediction"] for p in result["predictions"]]
    out["model"] = f"{model.name} v{model.version}"
    buffer = io.StringIO()
    out.to_csv(buffer, index=False)
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="predictions.csv"'})
