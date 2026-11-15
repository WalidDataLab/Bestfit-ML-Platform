"""Configuration objects shared by the engine and the API."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

CLASSIFICATION_OBJECTIVES = ["f1_macro", "f1_weighted", "recall", "precision", "roc_auc", "pr_auc"]
REGRESSION_OBJECTIVES = ["rmse", "mae", "r2"]

# Example weights from the specification. They are *not* universal defaults:
# the default configuration ranks on predictive performance only.
EXAMPLE_WEIGHTS = {
    "performance": 0.60,
    "training_speed": 0.10,
    "inference_speed": 0.15,
    "memory": 0.10,
    "model_size": 0.05,
}


class SelectionConfig(BaseModel):
    """How the "best" model is chosen. Never uses the test set."""

    basis: Literal["cv", "validation"] = Field(
        "cv", description="Which estimate of the primary metric is used for ranking.")
    weights: Dict[str, float] = Field(
        default_factory=lambda: {"performance": 1.0, "training_speed": 0.0,
                                 "inference_speed": 0.0, "memory": 0.0, "model_size": 0.0})
    min_primary_score: Optional[float] = Field(
        None, description="Quality gate. Models worse than this value on the primary metric "
                          "are filtered out (>= for higher-is-better metrics, <= otherwise).")

    @model_validator(mode="after")
    def _check_weights(self):
        allowed = {"performance", "training_speed", "inference_speed", "memory", "model_size"}
        unknown = set(self.weights) - allowed
        if unknown:
            raise ValueError(f"Unknown weight keys: {sorted(unknown)}. Allowed: {sorted(allowed)}")
        if any(v < 0 for v in self.weights.values()):
            raise ValueError("Weights must be non-negative.")
        if sum(self.weights.values()) <= 0:
            raise ValueError("At least one weight must be positive.")
        return self


class TuningConfig(BaseModel):
    enabled: bool = False
    strategy: Literal["random", "grid"] = "random"
    n_iter: int = Field(10, ge=1, le=200)
    cv_folds: int = Field(3, ge=2, le=10)
    models: Optional[List[str]] = Field(
        None, description="Algorithm keys to tune. If omitted, the top_k baseline models are tuned.")
    top_k: int = Field(1, ge=1, le=10)


class CostConfig(BaseModel):
    """Optional cost-sensitive evaluation for binary classification."""

    enabled: bool = False
    false_negative_cost: float = Field(5.0, ge=0)
    false_positive_cost: float = Field(1.0, ge=0)


class TrainingConfig(BaseModel):
    target: str
    problem_type: Optional[Literal["classification", "regression"]] = None
    exclude_columns: Optional[List[str]] = Field(
        None, description="Columns not used as features. If omitted, the profiler's suggested "
                          "exclusions (IDs, constants, dates, duplicates) are applied and reported.")
    algorithms: Optional[List[str]] = Field(None, description="Algorithm keys. Omit to run all.")

    train_size: float = Field(0.70, gt=0, lt=1)
    validation_size: float = Field(0.15, gt=0, lt=1)
    test_size: float = Field(0.15, gt=0, lt=1)
    split_strategy: Literal["random", "time"] = "random"
    time_column: Optional[str] = None
    cv_folds: int = Field(5, ge=2, le=20)
    random_state: int = 42

    primary_metric: Optional[str] = None
    positive_class: Optional[str] = None

    numeric_imputation: Literal["median", "mean"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "most_frequent"
    max_categories: int = Field(50, ge=2, le=1000, description="Cap on one-hot columns per feature.")
    svm_probability: bool = Field(
        False, description="Enable Platt-scaled probability estimates for SVM (slower).")

    n_jobs: int = Field(1, description="Parallelism inside estimators. 1 keeps benchmarks comparable.")
    time_budget_seconds: float = Field(1800, gt=0)
    max_rows: Optional[int] = Field(None, ge=50)
    output_unit: Optional[str] = None

    tuning: TuningConfig = Field(default_factory=TuningConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)

    @model_validator(mode="after")
    def _check_split(self):
        total = self.train_size + self.validation_size + self.test_size
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_size + validation_size + test_size must equal 1.0 (got {total:.3f}).")
        if self.split_strategy == "time" and not self.time_column:
            raise ValueError("split_strategy='time' requires time_column.")
        return self
