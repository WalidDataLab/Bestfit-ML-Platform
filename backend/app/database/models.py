"""Database tables. Uploaded files and model binaries live on disk; only metadata is stored here."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship

from .session import Base


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"
    id = Column(String(32), primary_key=True, default=new_id)
    name = Column(String(200), nullable=False)
    original_filename = Column(String(255), nullable=False)
    stored_path = Column(String(500), nullable=False)       # relative to the datasets directory
    upload_timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    n_rows = Column(Integer, nullable=False)
    n_columns = Column(Integer, nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    memory_bytes = Column(Integer)
    read_info = Column(JSON)
    selected_target = Column(String(255))
    problem_type = Column(String(20))
    excluded_columns = Column(JSON)                          # None = not configured yet
    preprocessing_config = Column(JSON)
    profile = Column(JSON)
    target_analysis = Column(JSON)
    experiments = relationship("Experiment", back_populates="dataset", cascade="all, delete-orphan")
    models = relationship("ModelVersion", back_populates="dataset", cascade="all, delete-orphan")


class Experiment(Base):
    __tablename__ = "experiments"
    id = Column(String(32), primary_key=True, default=new_id)
    dataset_id = Column(String(32), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(20), default="queued", nullable=False)   # queued|running|completed|failed
    progress = Column(Float, default=0.0)
    message = Column(String(300))
    config = Column(JSON)
    results = Column(JSON)
    error = Column(Text)
    selected_run_id = Column(String(32))
    test_evaluations = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    started_at = Column(DateTime(timezone=True))
    finished_at = Column(DateTime(timezone=True))
    dataset = relationship("Dataset", back_populates="experiments")
    runs = relationship("ModelRun", back_populates="experiment", cascade="all, delete-orphan")


class ModelRun(Base):
    __tablename__ = "model_runs"
    id = Column(String(32), primary_key=True)
    experiment_id = Column(String(32), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    algorithm = Column(String(60), nullable=False)
    name = Column(String(120), nullable=False)
    tuned = Column(Boolean, default=False)
    status = Column(String(20), nullable=False)
    error = Column(Text)
    rank = Column(Integer)
    score = Column(Float)
    hyperparameters = Column(JSON)
    benchmark = Column(JSON)
    artifact = Column(String(255))
    experiment = relationship("Experiment", back_populates="runs")
    metrics = relationship("ModelMetric", back_populates="run", cascade="all, delete-orphan")


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(32), ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    split = Column(String(20), nullable=False)               # cv | validation | test
    name = Column(String(60), nullable=False)
    value = Column(Float)
    std = Column(Float)
    run = relationship("ModelRun", back_populates="metrics")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "name", "version", name="uq_model_name_version"),)
    id = Column(String(32), primary_key=True, default=new_id)
    dataset_id = Column(String(32), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    experiment_id = Column(String(32))
    run_id = Column(String(32))
    name = Column(String(200), nullable=False)
    version = Column(Integer, nullable=False)
    algorithm = Column(String(60), nullable=False)
    algorithm_name = Column(String(120))
    problem_type = Column(String(20), nullable=False)
    target = Column(String(255), nullable=False)
    classes = Column(JSON)
    positive_class = Column(String(255))
    decision_threshold = Column(Float)
    probabilities_available = Column(Boolean, default=False)
    output_unit = Column(String(60))
    feature_schema = Column(JSON)
    preprocessing = Column(JSON)
    hyperparameters = Column(JSON)
    cv_results = Column(JSON)
    validation_results = Column(JSON)
    test_results = Column(JSON)
    resources = Column(JSON)
    selection_reason = Column(Text)
    is_active = Column(Boolean, default=False)
    path = Column(String(500))
    sha256 = Column(String(64))
    size_bytes = Column(Integer)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    dataset = relationship("Dataset", back_populates="models")
    predictions = relationship("PredictionLog", back_populates="model", cascade="all, delete-orphan")


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(32), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    kind = Column(String(10), nullable=False)                # single | batch
    n_records = Column(Integer, nullable=False)
    latency_ms = Column(Float)
    request_summary = Column(JSON)
    response_summary = Column(JSON)
    model = relationship("ModelVersion", back_populates="predictions")
