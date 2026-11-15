"""Pydantic request / response schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from automl.config import SelectionConfig, TrainingConfig


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


# ----------------------------- datasets ----------------------------------- #
class DatasetOut(ORMModel):
    id: str
    name: str
    original_filename: str
    upload_timestamp: datetime
    n_rows: int
    n_columns: int
    file_size_bytes: int
    memory_bytes: Optional[int] = None
    read_info: Optional[dict] = None
    selected_target: Optional[str] = None
    problem_type: Optional[str] = None
    excluded_columns: Optional[List[str]] = None
    preprocessing_config: Optional[dict] = None


class DatasetUploadOut(DatasetOut):
    quality_warnings: List[str] = []
    suggested_exclusions: List[dict] = []


class TargetRequest(BaseModel):
    target: str
    problem_type: Optional[Literal["classification", "regression"]] = Field(
        None, description="Manual override of the detected problem type.")


class DatasetUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    excluded_columns: Optional[List[str]] = None
    preprocessing_config: Optional[dict] = None


# ----------------------------- training ----------------------------------- #
class TrainRequest(TrainingConfig):
    """Training configuration. ``target`` defaults to the target saved on the dataset."""
    target: Optional[str] = None  # type: ignore[assignment]


class ExperimentOut(ORMModel):
    id: str
    dataset_id: str
    status: str
    progress: Optional[float] = 0.0
    message: Optional[str] = None
    error: Optional[str] = None
    selected_run_id: Optional[str] = None
    test_evaluations: Optional[int] = 0
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    config: Optional[dict] = None


class RerankRequest(SelectionConfig):
    save: bool = Field(False, description="Persist the new ranking as the experiment's selection.")


class SelectModelRequest(BaseModel):
    run_id: Optional[str] = Field(None, description="Run to register. Defaults to the automatically selected run.")
    model_name: Optional[str] = Field(None, min_length=1, max_length=200)
    activate: bool = True
    refit_on_train_validation: bool = Field(
        True, description="Refit the chosen pipeline on train + validation before the final test evaluation.")
    decision_threshold: Optional[float] = Field(None, gt=0, lt=1)
    use_cost_optimal_threshold: bool = False
    model_config = ConfigDict(protected_namespaces=())


# ----------------------------- models -------------------------------------- #
class ModelOut(ORMModel):
    id: str
    dataset_id: str
    experiment_id: Optional[str] = None
    run_id: Optional[str] = None
    name: str
    version: int
    algorithm: str
    algorithm_name: Optional[str] = None
    problem_type: str
    target: str
    classes: Optional[List[str]] = None
    positive_class: Optional[str] = None
    decision_threshold: Optional[float] = None
    probabilities_available: Optional[bool] = False
    output_unit: Optional[str] = None
    is_active: bool
    size_bytes: Optional[int] = None
    created_at: Optional[datetime] = None
    selection_reason: Optional[str] = None


class ModelDetail(ModelOut):
    feature_schema: Optional[List[dict]] = None
    preprocessing: Optional[List[dict]] = None
    hyperparameters: Optional[dict] = None
    cv_results: Optional[dict] = None
    validation_results: Optional[dict] = None
    test_results: Optional[dict] = None
    resources: Optional[dict] = None
    sha256: Optional[str] = None
    path: Optional[str] = None


# ----------------------------- predictions --------------------------------- #
class PredictRequest(BaseModel):
    record: Optional[Dict[str, Any]] = Field(None, description="One record: feature name -> value.")
    records: Optional[List[Dict[str, Any]]] = Field(None, description="Several records.")
    strict: bool = Field(False, description="Reject unexpected fields instead of ignoring them with a warning.")

    @model_validator(mode="after")
    def _one_of(self):
        if (self.record is None) == (self.records is None):
            raise ValueError("Provide exactly one of 'record' or 'records'.")
        if self.records is not None and not self.records:
            raise ValueError("'records' must not be empty.")
        return self


class PredictionOut(BaseModel):
    model_id: str
    model_name: str
    model_version: int
    algorithm: str
    problem_type: str
    target: str
    n_records: int
    predictions: List[dict]
    warnings: List[str] = []
    decision_threshold: Optional[float] = None
    positive_class: Optional[str] = None
    output_unit: Optional[str] = None
    caveat: str
    latency_ms: float
    model_config = ConfigDict(protected_namespaces=())
