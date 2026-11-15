"""Model explainability: permutation importance, native importances, coefficients, optional SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .dataset_profiler import detect_sensitive_columns
from .evaluation import METRIC_INFO, make_scorer_for
from .utils import to_jsonable

LIMITATIONS = [
    "Feature importance describes how the model uses a feature, not whether the feature causes the outcome. "
    "It is not evidence of causality.",
    "Correlated features share or hide importance: permuting one of two correlated features barely hurts the "
    "model, so both can look unimportant, while impurity-based importance may split credit arbitrarily.",
    "Impurity-based importances of tree models are computed on training data and are biased towards "
    "high-cardinality and continuous features.",
    "Coefficients are only comparable across features because inputs are standardised, and their sign and size "
    "change when correlated features are added or removed.",
    "Importances are specific to this model, this dataset and this metric; another well-performing model can "
    "rely on different features.",
]


def _correlation_warnings(X: pd.DataFrame, threshold: float = 0.8, limit: int = 15) -> list[str]:
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] < 2:
        return []
    corr = numeric.iloc[:, :60].corr().abs()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.notna(value) and value >= threshold:
                pairs.append((value, cols[i], cols[j]))
    pairs.sort(reverse=True)
    return [f"'{a}' and '{b}' are strongly correlated (|r| = {v:.2f}); their individual importances are unreliable."
            for v, a, b in pairs[:limit]]


def _top(names, values, top_n, extra=None):
    order = np.argsort(-np.abs(np.asarray(values, dtype=float)))[:top_n]
    rows = []
    for i in order:
        row = {"feature": str(names[i]), "importance": float(values[i])}
        if extra:
            row.update({k: float(v[i]) for k, v in extra.items()})
        rows.append(row)
    return rows


def explain_model(pipeline, X_val: pd.DataFrame, y_val, problem_type: str, metric: str,
                  positive_class=None, top_n: int = 25, max_rows: int = 2000, n_repeats: int = 5,
                  random_state: int = 42, with_shap: bool = False) -> dict:
    """Compute the available explanations for a fitted pipeline on validation data."""
    if len(X_val) > max_rows:
        X_val = X_val.sample(n=max_rows, random_state=random_state)
        y_val = pd.Series(y_val).loc[X_val.index] if isinstance(y_val, pd.Series) else y_val
    result: dict = {"metric": metric, "metric_label": METRIC_INFO[metric][0], "n_rows_used": int(len(X_val)),
                    "limitations": LIMITATIONS, "correlation_warnings": _correlation_warnings(X_val),
                    "sensitive_features": detect_sensitive_columns(X_val.columns),
                    "permutation_importance": None, "native_importance": None, "coefficients": None, "shap": None}

    # Permutation importance on raw input columns (model agnostic, uses held-out validation rows).
    try:
        scorer = make_scorer_for(metric, problem_type, positive_class)
        perm = permutation_importance(pipeline, X_val, y_val, scoring=scorer, n_repeats=n_repeats,
                                      random_state=random_state, n_jobs=1)
        result["permutation_importance"] = {
            "description": (f"Mean drop in validation {METRIC_INFO[metric][0]} when a feature column is shuffled "
                            f"({n_repeats} repeats). Values near zero or negative mean the model does not rely on it."),
            "features": _top(list(X_val.columns), perm.importances_mean, top_n, {"std": perm.importances_std})}
    except Exception as exc:
        result["permutation_importance"] = {"error": f"{type(exc).__name__}: {exc}"}

    model = pipeline.named_steps["model"]
    try:
        names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    except Exception:
        names = None
    if names is not None and hasattr(model, "feature_importances_"):
        try:
            result["native_importance"] = {
                "description": "Impurity-based importance learned by the tree model (encoded feature level).",
                "features": _top(names, model.feature_importances_, top_n)}
        except Exception as exc:  # e.g. AdaBoost with degenerate estimators
            result["native_importance"] = {"error": f"{type(exc).__name__}: {exc}"}
    if names is not None and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        multiclass = coef.ndim == 2 and coef.shape[0] > 1
        values = np.abs(coef).mean(axis=0) if multiclass else coef.ravel()
        if len(values) == len(names):
            if multiclass:
                description = "Mean absolute coefficient across classes (standardised inputs)."
            elif problem_type == "classification":
                description = (f"Model coefficients on standardised inputs. Positive values push towards class "
                               f"'{model.classes_[1]}'.")
            else:
                description = "Model coefficients on standardised inputs. Sign shows the direction of the effect."
            result["coefficients"] = {"description": description, "features": _top(names, values, top_n)}

    if with_shap:
        result["shap"] = _shap_summary(pipeline, X_val, names, top_n, random_state)
    else:
        result["shap"] = {"available": False, "message": "SHAP was not requested."}
    return to_jsonable(result)


def _shap_summary(pipeline, X: pd.DataFrame, names, top_n: int, random_state: int, max_rows: int = 300) -> dict:
    """Optional SHAP values for tree models. Requires the 'shap' package."""
    try:
        import shap  # noqa: WPS433 (optional dependency)
    except ImportError:
        return {"available": False, "message": "The optional 'shap' package is not installed (pip install shap)."}
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_") or names is None:
        return {"available": False, "message": "SHAP is only wired for tree-based models in this version."}
    try:
        sample = X.sample(n=min(max_rows, len(X)), random_state=random_state)
        transformed = pipeline.named_steps["preprocessor"].transform(sample)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        values = shap.TreeExplainer(model).shap_values(transformed)
        arr = np.abs(np.asarray(values[-1] if isinstance(values, list) else values, dtype=float))
        while arr.ndim > 1:
            axis = 0 if arr.shape[0] != len(names) or arr.ndim == 2 and arr.shape[1] == len(names) else 1
            arr = arr.mean(axis=axis) if arr.shape[axis] != len(names) else arr.mean(axis=1 - axis if arr.ndim == 2 else -1)
        return {"available": True, "description": "Mean absolute SHAP value per encoded feature (TreeExplainer).",
                "n_rows_used": int(len(sample)), "features": _top(names, arr, top_n)}
    except Exception as exc:
        return {"available": False, "message": f"SHAP computation failed: {type(exc).__name__}: {exc}"}
