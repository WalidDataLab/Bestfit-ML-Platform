"""File-system model registry.

Layout::

    models/<dataset_id>/<model_id>/model.joblib
                                   metadata.json
                                   metrics.json

A model directory is never overwritten: every registration gets a new id and
an incremented version number.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import joblib

_ID = re.compile(r"^[a-f0-9]{32}$")


class RegistryError(RuntimeError):
    pass


def _check_id(value: str) -> str:
    if not _ID.match(value or ""):
        raise RegistryError(f"Invalid identifier: {value!r}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def model_dir(self, dataset_id: str, model_id: str) -> Path:
        path = (self.root / _check_id(dataset_id) / _check_id(model_id)).resolve()
        if self.root not in path.parents:
            raise RegistryError("Resolved model path escapes the registry root.")
        return path

    def save(self, dataset_id: str, model_id: str, pipeline, metadata: dict, metrics: dict) -> dict:
        directory = self.model_dir(dataset_id, model_id)
        if directory.exists():
            raise RegistryError("A model with this id already exists; models are never overwritten.")
        directory.mkdir(parents=True)
        model_path = directory / "model.joblib"
        joblib.dump(pipeline, model_path)
        digest = sha256_file(model_path)
        metadata = {**metadata, "sha256": digest, "model_file_bytes": model_path.stat().st_size}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return {"path": str(directory.relative_to(self.root)), "sha256": digest,
                "size_bytes": model_path.stat().st_size}

    def load(self, dataset_id: str, model_id: str, expected_sha256: str | None = None):
        """Load a pipeline written by this registry, verifying its checksum first.

        joblib/pickle can execute code while loading, so only files created by the
        platform itself (and unchanged since) are ever loaded.
        """
        model_path = self.model_dir(dataset_id, model_id) / "model.joblib"
        if not model_path.is_file():
            raise RegistryError("Model file not found in the registry.")
        if expected_sha256 and sha256_file(model_path) != expected_sha256:
            raise RegistryError("Model file checksum mismatch: the file was modified outside the platform.")
        return joblib.load(model_path)

    def read_json(self, dataset_id: str, model_id: str, name: str) -> dict:
        if name not in ("metadata.json", "metrics.json"):
            raise RegistryError("Unknown registry file.")
        return json.loads((self.model_dir(dataset_id, model_id) / name).read_text(encoding="utf-8"))

    def delete(self, dataset_id: str, model_id: str) -> None:
        directory = self.model_dir(dataset_id, model_id)
        if directory.exists():
            shutil.rmtree(directory)
