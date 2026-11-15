"""Dataset upload, storage, profiling and target configuration."""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

import pandas as pd
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from automl.data_io import ALLOWED_EXTENSIONS, DatasetReadError, read_dataset
from automl.dataset_profiler import profile_dataset
from automl.problem_detection import analyse_target

from ..core.config import get_settings
from ..core.security import ensure_within, safe_filename, validate_id
from ..database import models as m

log = logging.getLogger(__name__)
_CHUNK = 1024 * 1024


def save_upload_to_temp(upload: UploadFile, allowed: set[str] = ALLOWED_EXTENSIONS) -> tuple[Path, str, int]:
    """Stream an upload to a temporary file while enforcing extension and size limits."""
    settings = get_settings()
    filename = safe_filename(upload.filename)
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Unsupported file type '{ext or '(none)'}'. Allowed: {', '.join(sorted(allowed))}.")
    limit = int(settings.max_upload_mb * 1024 * 1024)
    tmp_path = settings.tmp_dir / f"{uuid.uuid4().hex}{ext}"
    size = 0
    try:
        with open(tmp_path, "wb") as out:
            while chunk := upload.file.read(_CHUNK):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413,
                                        f"File is larger than the {settings.max_upload_mb:g} MB limit.")
                out.write(chunk)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    if size == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty.")
    return tmp_path, filename, size


def create_dataset(db: Session, upload: UploadFile, name: str | None = None) -> m.Dataset:
    settings = get_settings()
    tmp_path, filename, size = save_upload_to_temp(upload)
    try:
        try:
            df, read_info = read_dataset(tmp_path)
        except DatasetReadError as exc:
            raise HTTPException(422, f"The file could not be read: {exc}") from exc
        dataset_id = uuid.uuid4().hex
        target_dir = settings.datasets_dir / dataset_id
        target_dir.mkdir(parents=True)
        final_path = ensure_within(settings.datasets_dir, target_dir / filename)
        shutil.move(str(tmp_path), final_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    profile = profile_dataset(df)
    dataset = m.Dataset(
        id=dataset_id, name=(name or Path(filename).stem)[:200], original_filename=filename,
        stored_path=f"{dataset_id}/{filename}", n_rows=int(df.shape[0]), n_columns=int(df.shape[1]),
        file_size_bytes=size, memory_bytes=profile["memory_bytes"], read_info=read_info, profile=profile)
    db.add(dataset)
    db.commit()
    log.info("Dataset %s uploaded (%s, %d rows, %d columns)", dataset_id, filename, df.shape[0], df.shape[1])
    return dataset


def get_dataset(db: Session, dataset_id: str) -> m.Dataset:
    dataset = db.get(m.Dataset, validate_id(dataset_id, "dataset"))
    if dataset is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found.")
    return dataset


def dataset_path(dataset: m.Dataset) -> Path:
    settings = get_settings()
    return ensure_within(settings.datasets_dir, settings.datasets_dir / dataset.stored_path)


def load_dataframe(dataset: m.Dataset) -> pd.DataFrame:
    path = dataset_path(dataset)
    if not path.is_file():
        raise HTTPException(status.HTTP_410_GONE, "The dataset file is missing from storage.")
    df, _ = read_dataset(path)
    return df


def set_target(db: Session, dataset: m.Dataset, target: str, problem_type: str | None) -> dict:
    df = load_dataframe(dataset)
    try:
        analysis = analyse_target(df, target, problem_type)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    suggestions = [s for s in dataset.profile.get("suggested_exclusions", []) if s["column"] != target]
    analysis["suggested_exclusions"] = suggestions
    dataset.selected_target = target
    dataset.problem_type = analysis["problem_type"]
    dataset.target_analysis = analysis
    if dataset.excluded_columns is not None:
        dataset.excluded_columns = [c for c in dataset.excluded_columns if c != target]
    db.commit()
    return analysis


def update_dataset(db: Session, dataset: m.Dataset, name=None, excluded_columns=None, preprocessing_config=None) -> m.Dataset:
    if name is not None:
        dataset.name = name
    if excluded_columns is not None:
        known = {c["name"] for c in dataset.profile["columns"]}
        unknown = [c for c in excluded_columns if c not in known]
        if unknown:
            raise HTTPException(422, f"Unknown columns: {unknown}")
        if dataset.selected_target in excluded_columns:
            raise HTTPException(422, "The target column cannot be excluded.")
        dataset.excluded_columns = list(dict.fromkeys(excluded_columns))
    if preprocessing_config is not None:
        dataset.preprocessing_config = preprocessing_config
    db.commit()
    return dataset


def delete_dataset(db: Session, dataset: m.Dataset, force: bool = False) -> dict:
    settings = get_settings()
    n_models = len(dataset.models)
    if n_models and not force:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Dataset has {n_models} registered model(s). Delete them first or pass force=true.")
    experiment_ids = [e.id for e in dataset.experiments]
    dataset_id = dataset.id
    db.delete(dataset)
    db.commit()
    for directory in ([settings.datasets_dir / dataset_id, settings.models_dir / dataset_id]
                      + [settings.experiments_dir / e for e in experiment_ids]
                      + [settings.reports_dir / e for e in experiment_ids]):
        shutil.rmtree(ensure_within(settings.storage_dir, directory), ignore_errors=True)
    return {"deleted": True, "dataset_id": dataset_id, "deleted_experiments": len(experiment_ids),
            "deleted_models": n_models}
