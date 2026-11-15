"""Dataset management endpoints."""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import models as m
from ..database.session import get_db
from ..schemas.common import (DatasetOut, DatasetUpdate, DatasetUploadOut, ExperimentOut, TargetRequest,
                              TrainRequest)
from ..services import dataset_service, training_service

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetUploadOut, status_code=status.HTTP_201_CREATED,
             summary="Upload a CSV or XLSX dataset")
def upload_dataset(file: UploadFile = File(...), name: Optional[str] = Form(None), db: Session = Depends(get_db)):
    dataset = dataset_service.create_dataset(db, file, name)
    out = DatasetUploadOut.model_validate(dataset)
    out.quality_warnings = dataset.profile["quality_warnings"]
    out.suggested_exclusions = dataset.profile["suggested_exclusions"]
    return out


@router.get("", response_model=List[DatasetOut], summary="List datasets")
def list_datasets(db: Session = Depends(get_db)):
    return db.scalars(select(m.Dataset).order_by(m.Dataset.upload_timestamp.desc())).all()


@router.get("/{dataset_id}", response_model=DatasetOut, summary="Dataset metadata")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    return dataset_service.get_dataset(db, dataset_id)


@router.patch("/{dataset_id}", response_model=DatasetOut, summary="Rename / configure excluded columns")
def update_dataset(dataset_id: str, body: DatasetUpdate, db: Session = Depends(get_db)):
    dataset = dataset_service.get_dataset(db, dataset_id)
    return dataset_service.update_dataset(db, dataset, body.name, body.excluded_columns, body.preprocessing_config)


@router.delete("/{dataset_id}", summary="Delete a dataset with its experiments")
def delete_dataset(dataset_id: str, force: bool = Query(False, description="Also delete registered models."),
                   db: Session = Depends(get_db)):
    return dataset_service.delete_dataset(db, dataset_service.get_dataset(db, dataset_id), force)


@router.get("/{dataset_id}/profile", summary="Automatic dataset profile and data-quality warnings")
def dataset_profile(dataset_id: str, db: Session = Depends(get_db)):
    dataset = dataset_service.get_dataset(db, dataset_id)
    return {"dataset_id": dataset.id, "name": dataset.name, "file_size_bytes": dataset.file_size_bytes,
            "selected_target": dataset.selected_target, "problem_type": dataset.problem_type,
            "excluded_columns": dataset.excluded_columns, "target_analysis": dataset.target_analysis,
            **dataset.profile}


@router.post("/{dataset_id}/target", summary="Select the target column and detect the problem type")
def select_target(dataset_id: str, body: TargetRequest, db: Session = Depends(get_db)):
    dataset = dataset_service.get_dataset(db, dataset_id)
    return dataset_service.set_target(db, dataset, body.target, body.problem_type)


@router.post("/{dataset_id}/train", response_model=ExperimentOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Start a benchmark experiment (background job)")
def train(dataset_id: str, body: TrainRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    dataset = dataset_service.get_dataset(db, dataset_id)
    config = training_service.build_config(dataset, body)
    experiment = training_service.create_experiment(db, dataset, config)
    background.add_task(training_service.run_experiment_job, experiment.id)
    return experiment


@router.get("/{dataset_id}/experiments", response_model=List[ExperimentOut], summary="Experiments of a dataset")
def dataset_experiments(dataset_id: str, db: Session = Depends(get_db)):
    dataset = dataset_service.get_dataset(db, dataset_id)
    return db.scalars(select(m.Experiment).where(m.Experiment.dataset_id == dataset.id)
                      .order_by(m.Experiment.created_at.desc())).all()
