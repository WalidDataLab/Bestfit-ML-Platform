"""Target analysis: classification vs regression, distribution, suitability."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .utils import normalise_label, to_jsonable

LEAKAGE_EXPLANATION = (
    "Target leakage happens when a feature contains information that would not be available at "
    "prediction time, or that is a direct consequence of the target (for example a 'recovery amount' "
    "column when predicting default). A model trained with leaking features looks excellent during "
    "evaluation but fails in production, because the leaked signal is missing or meaningless when a "
    "real prediction is needed. Exclude identifiers, columns created after the outcome was known and "
    "any column you cannot supply for a new record."
)
_REG_NAME = re.compile(r"(price|amount|cost|salary|income|revenue|score|age|count|qty|quantity|duration|value|rate)", re.I)
_CLS_NAME = re.compile(r"(class|label|category|type|flag|default|churn|fraud|status|outcome|is_|has_|survived|species)", re.I)


def detect_problem_type(target: pd.Series) -> dict:
    """Suggest a problem type using dtype, value structure and naming, not only cardinality."""
    s = target.dropna()
    n = len(s)
    n_unique = int(s.nunique())
    reasons: list[str] = []
    name = str(target.name)

    if n == 0:
        return {"problem_type": "classification", "confidence": "low",
                "reasons": ["Target has no non-missing values."], "n_unique": 0}

    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        reasons.append(f"Target dtype is non-numeric ({target.dtype}), so values are categories.")
        return {"problem_type": "classification", "confidence": "high", "reasons": reasons, "n_unique": n_unique}

    values = s.to_numpy(dtype=float)
    integer_valued = bool(np.all(np.mod(values[np.isfinite(values)], 1) == 0))
    ratio = n_unique / n

    if not integer_valued:
        reasons.append("Target contains non-integer numeric values, which indicates a continuous quantity.")
        return {"problem_type": "regression", "confidence": "high", "reasons": reasons, "n_unique": n_unique}

    if n_unique <= 2:
        reasons.append(f"Target has {n_unique} distinct integer values.")
        return {"problem_type": "classification", "confidence": "high", "reasons": reasons, "n_unique": n_unique}

    # Integer-valued with more than two values: weigh several signals.
    score = 0  # positive -> classification
    if n_unique <= 20:
        score += 1
        reasons.append(f"Only {n_unique} distinct integer values.")
    else:
        score -= 2
        reasons.append(f"{n_unique} distinct integer values is a lot for class labels.")
    if ratio < 0.05:
        score += 1
        reasons.append(f"Distinct values are {ratio:.1%} of the rows (labels repeat often).")
    elif ratio > 0.2:
        score -= 1
        reasons.append(f"Distinct values are {ratio:.1%} of the rows (few repeats).")
    uniq = np.sort(np.unique(values))
    if uniq[0] in (0, 1) and np.all(np.diff(uniq) == 1) and n_unique <= 10:
        score += 1
        reasons.append("Values are consecutive small integers starting at 0/1, typical of encoded classes.")
    if float(uniq[-1] - uniq[0]) > 100:
        score -= 1
        reasons.append("Value range is wide, typical of a measured quantity.")
    if _CLS_NAME.search(name):
        score += 1
        reasons.append(f"Column name '{name}' suggests a categorical outcome.")
    if _REG_NAME.search(name):
        score -= 1
        reasons.append(f"Column name '{name}' suggests a numeric quantity.")

    problem = "classification" if score > 0 else "regression"
    confidence = "medium" if abs(score) >= 2 else "low"
    return {"problem_type": problem, "confidence": confidence, "reasons": reasons, "n_unique": n_unique}


def analyse_target(df: pd.DataFrame, target: str, problem_type: str | None = None, cv_folds: int = 5) -> dict:
    """Describe the target column and warn if it looks unsuitable."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available columns: {list(df.columns)}")
    s = df[target]
    detection = detect_problem_type(s)
    final_type = problem_type or detection["problem_type"]
    n_missing = int(s.isna().sum())
    warnings_: list[str] = []
    if problem_type and problem_type != detection["problem_type"]:
        warnings_.append(f"Problem type manually set to {problem_type}; automatic detection suggested "
                         f"{detection['problem_type']}.")
    if n_missing:
        warnings_.append(f"{n_missing} rows have a missing target and will be excluded from training (reported, not silent).")
    if detection["confidence"] == "low":
        warnings_.append("Automatic problem-type detection has low confidence; please confirm the task type.")

    result = {
        "target": target, "detected_problem_type": detection["problem_type"],
        "problem_type": final_type, "confidence": detection["confidence"],
        "detection_reasons": detection["reasons"], "n_missing_target": n_missing,
        "n_unique": detection["n_unique"], "leakage_explanation": LEAKAGE_EXPLANATION,
    }
    non_null = s.dropna()
    if non_null.nunique() <= 1:
        warnings_.append("Target has a single distinct value: nothing can be learned.")

    if final_type == "classification":
        labels = non_null.map(normalise_label)
        counts = labels.value_counts()
        n_classes = int(len(counts))
        dist = [{"class": str(k), "count": int(v), "pct": round(100 * v / len(labels), 2)} for k, v in counts.items()]
        minority_pct = float(100 * counts.min() / len(labels)) if len(labels) else 0.0
        imbalance_ratio = float(counts.max() / counts.min()) if n_classes > 1 else None
        if n_classes > 50 or (len(labels) and n_classes / len(labels) > 0.2):
            warnings_.append(f"Target has {n_classes} classes; it may be an identifier, free text or a "
                             "continuous quantity rather than a class label.")
        if n_classes > 1 and counts.min() < cv_folds:
            rare = [str(k) for k, v in counts.items() if v < cv_folds]
            warnings_.append(f"Classes with fewer than {cv_folds} samples cannot be stratified reliably: {rare[:10]}.")
        if n_classes > 1 and minority_pct < 10:
            warnings_.append(f"Strong class imbalance: the smallest class is {minority_pct:.1f}% of rows. "
                             "Accuracy will be misleading; prefer F1, recall, PR-AUC or balanced accuracy.")
        elif n_classes > 1 and imbalance_ratio and imbalance_ratio >= 1.5:
            warnings_.append(f"Moderate class imbalance (largest/smallest class ratio {imbalance_ratio:.1f}).")
        result.update({
            "task": "binary" if n_classes == 2 else "multiclass", "n_classes": n_classes,
            "distribution": dist[:100],
            "imbalance": {"minority_class": str(counts.idxmin()) if n_classes else None,
                          "minority_pct": round(minority_pct, 2), "imbalance_ratio": imbalance_ratio},
            "suggested_positive_class": default_positive_class([str(c) for c in counts.index], counts),
        })
    else:
        numeric = pd.to_numeric(non_null, errors="coerce")
        bad = int(numeric.isna().sum())
        if bad:
            warnings_.append(f"{bad} target values are not numeric and would be dropped for regression.")
        numeric = numeric.dropna()
        if len(numeric):
            hist_counts, edges = np.histogram(numeric, bins=min(30, max(5, int(np.sqrt(len(numeric))))))
            skew = float(numeric.skew()) if len(numeric) > 2 else 0.0
            if abs(skew) > 2:
                warnings_.append(f"Target is strongly skewed (skewness {skew:.2f}); errors will be dominated by large values.")
            result.update({
                "task": "regression",
                "summary": {"mean": float(numeric.mean()), "std": float(numeric.std()), "min": float(numeric.min()),
                            "median": float(numeric.median()), "max": float(numeric.max()), "skewness": skew},
                "histogram": {"counts": hist_counts.tolist(), "bin_edges": edges.tolist()},
            })
        else:
            warnings_.append("Target has no numeric values; regression is not possible.")
            result.update({"task": "regression", "summary": None, "histogram": None})
    result["warnings"] = warnings_
    return to_jsonable(result)


def default_positive_class(classes: list[str], counts: pd.Series | None = None) -> str | None:
    """Pick a default positive class for binary problems (overridable by the user)."""
    if len(classes) != 2:
        return None
    lowered = {c.lower(): c for c in classes}
    for candidate in ("1", "true", "yes", "y", "positive", "default", "fraud", "churn"):
        if candidate in lowered:
            return lowered[candidate]
    if counts is not None and len(counts) == 2:
        return str(counts.idxmin())  # minority class is usually the event of interest
    return sorted(classes)[-1]
