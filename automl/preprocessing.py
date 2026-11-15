"""Preprocessing built from scikit-learn Pipeline + ColumnTransformer.

The preprocessor is always the first step of the saved pipeline, so it is
fitted on training data only (inside each CV fold as well) and is applied
unchanged to unseen records at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .base import ModelSpec
from .utils import is_numeric_feature, normalise_label, to_jsonable


# The two functions below are module-level so the pipeline can be serialised.
def replace_infinite(X):
    """Turn +/-inf into NaN so the imputer handles them like missing values."""
    if isinstance(X, pd.DataFrame):
        return X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X


def to_category_strings(X):
    """Canonical string representation of categorical cells (NaN preserved)."""
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    return frame.apply(lambda s: s.map(normalise_label).astype(object)).to_numpy(dtype=object)


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [c for c in X.columns if is_numeric_feature(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, spec: ModelSpec, numeric_imputation: str = "median",
                       categorical_imputation: str = "most_frequent", max_categories: int = 50) -> ColumnTransformer:
    """Create an (unfitted) preprocessor adapted to the algorithm's requirements."""
    numeric, categorical = split_feature_types(X)
    transformers = []
    if numeric:
        steps = [("infinite_to_nan", FunctionTransformer(replace_infinite, feature_names_out="one-to-one")),
                 ("imputer", SimpleImputer(strategy=numeric_imputation))]
        if spec.needs_scaling:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), numeric))
    if categorical:
        imputer = (SimpleImputer(strategy="most_frequent") if categorical_imputation == "most_frequent"
                   else SimpleImputer(strategy="constant", fill_value="missing"))
        steps = [("to_string", FunctionTransformer(to_category_strings, feature_names_out="one-to-one")),
                 ("imputer", imputer),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=max_categories,
                                          sparse_output=not spec.requires_dense))]
        transformers.append(("categorical", Pipeline(steps), categorical))
    if not transformers:
        raise ValueError("No usable feature columns remain after exclusions.")
    return ColumnTransformer(transformers, remainder="drop",
                             sparse_threshold=0.0 if spec.requires_dense else 0.3,
                             verbose_feature_names_out=False)


def build_pipeline(X: pd.DataFrame, spec: ModelSpec, config, params: dict | None = None) -> Pipeline:
    pre = build_preprocessor(X, spec, config.numeric_imputation, config.categorical_imputation, config.max_categories)
    estimator = spec.build(random_state=config.random_state, n_jobs=config.n_jobs,
                           svm_probability=config.svm_probability)
    pipeline = Pipeline([("preprocessor", pre), ("model", estimator)])
    if params:
        pipeline.set_params(**adapt_param_names(pipeline, params))
    return pipeline


def adapt_param_names(pipeline: Pipeline, params: dict) -> dict:
    """Redirect ``model__x`` to ``model__estimator__x`` when the model is wrapped (calibrated SVM)."""
    if not hasattr(pipeline.named_steps["model"], "estimator"):
        return params
    valid = pipeline.get_params()
    return {(k if k in valid else k.replace("model__", "model__estimator__", 1)): v for k, v in params.items()}


def preprocessing_summary(X: pd.DataFrame, spec: ModelSpec, config) -> list[dict]:
    """Human-readable list of every transformation applied for this algorithm."""
    numeric, categorical = split_feature_types(X)
    summary = []
    if numeric:
        steps = ["replace +/-inf with missing", f"impute missing values with the training {config.numeric_imputation}"]
        steps.append("standardise (zero mean, unit variance)" if spec.needs_scaling
                     else "no scaling (not needed by this algorithm)")
        summary.append({"group": "numeric", "n_columns": len(numeric), "columns": numeric, "steps": steps})
    if categorical:
        imp = ("impute missing values with the most frequent training category"
               if config.categorical_imputation == "most_frequent" else "impute missing values with the constant 'missing'")
        summary.append({"group": "categorical", "n_columns": len(categorical), "columns": categorical, "steps": [
            "convert values to canonical strings", imp,
            f"one-hot encode (unknown categories ignored, at most {config.max_categories} columns per feature, "
            f"{'dense' if spec.requires_dense else 'sparse'} output)"]})
    summary.append({"group": "fitting", "n_columns": len(numeric) + len(categorical), "columns": [], "steps": [
        "all statistics (medians, means, scales, category lists) are learned on training rows only",
        "the preprocessor is stored inside the saved pipeline and reused at prediction time"]})
    return summary


def build_feature_schema(X: pd.DataFrame, max_listed_categories: int = 100) -> list[dict]:
    """Describe the raw input features expected at prediction time."""
    numeric, _ = split_feature_types(X)
    schema = []
    for col in X.columns:
        s = X[col]
        entry = {"name": col, "dtype": str(s.dtype), "missing_in_training": int(s.isna().sum())}
        if col in numeric:
            clean = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            entry.update({
                "kind": "numeric",
                "integer": bool(len(clean) and np.all(np.mod(clean, 1) == 0)),
                "min": float(clean.min()) if len(clean) else None,
                "max": float(clean.max()) if len(clean) else None,
                "median": float(clean.median()) if len(clean) else None,
            })
        else:
            counts = s.map(normalise_label).dropna().value_counts()
            entry.update({
                "kind": "categorical", "n_categories": int(len(counts)),
                "categories": [str(c) for c in counts.index[:max_listed_categories]],
                "categories_truncated": bool(len(counts) > max_listed_categories),
                "most_frequent": str(counts.index[0]) if len(counts) else None,
            })
        schema.append(entry)
    return to_jsonable(schema)
