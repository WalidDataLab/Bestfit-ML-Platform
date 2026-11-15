"""Application settings read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseModel):
    app_name: str = "BestFit ML Platform"
    storage_dir: Path
    database_url: str
    max_upload_mb: float = 50.0
    max_training_seconds: float = 1800.0
    max_training_rows: int = 200_000
    max_batch_rows: int = 100_000
    api_key: str | None = None
    cors_origins: list[str] = ["*"]
    log_level: str = "INFO"

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.storage_dir / "reports"

    @property
    def experiments_dir(self) -> Path:
        return self.storage_dir / "experiments"

    @property
    def tmp_dir(self) -> Path:
        return self.storage_dir / "tmp"

    def ensure_dirs(self) -> None:
        for d in (self.datasets_dir, self.models_dir, self.reports_dir, self.experiments_dir, self.tmp_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    storage = Path(os.getenv("AUTOML_STORAGE_DIR", PROJECT_ROOT / "storage")).resolve()
    settings = Settings(
        storage_dir=storage,
        database_url=os.getenv("AUTOML_DATABASE_URL", f"sqlite:///{storage / 'automl.db'}"),
        max_upload_mb=float(os.getenv("AUTOML_MAX_UPLOAD_MB", 50)),
        max_training_seconds=float(os.getenv("AUTOML_MAX_TRAINING_SECONDS", 1800)),
        max_training_rows=int(os.getenv("AUTOML_MAX_TRAINING_ROWS", 200_000)),
        max_batch_rows=int(os.getenv("AUTOML_MAX_BATCH_ROWS", 100_000)),
        api_key=os.getenv("AUTOML_API_KEY") or None,
        cors_origins=[o.strip() for o in os.getenv("AUTOML_CORS_ORIGINS", "*").split(",") if o.strip()],
        log_level=os.getenv("AUTOML_LOG_LEVEL", "INFO"),
    )
    settings.ensure_dirs()
    return settings
