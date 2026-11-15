"""Dataset profiling and data-quality checks."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .utils import is_numeric_feature, to_jsonable

HIGH_CARDINALITY_ABS = 50
HIGH_CARDINALITY_RATIO = 0.5
_ID_NAME = re.compile(r"(^|_|\b)(id|uuid|guid|index|row_?(num|number|id)?|key)($|_|\b)", re.I)
_DATE_NAME = re.compile(r"(date|time|timestamp|_at$|_dt$|^dt_|year_month)", re.I)

# Column-name keywords for attributes that are legally protected in many
# jurisdictions, plus common proxies. Name matching is a heuristic only.
SENSITIVE_KEYWORDS = {
    "sex": "sex/gender", "gender": "sex/gender", "age": "age", "birth": "age",
    "race": "race/ethnicity", "ethnic": "race/ethnicity", "religio": "religion",
    "marital": "marital status", "marriage": "marital status", "nationality": "nationality",
    "citizen": "nationality", "disab": "disability", "pregnan": "pregnancy",
    "zip": "location proxy", "postal": "location proxy", "postcode": "location proxy",
    "education": "socio-economic proxy",
}


def detect_sensitive_columns(columns) -> list[dict]:
    flagged = []
    for col in columns:
        tokens = re.split(r"[^a-z]+", str(col).lower())
        for keyword, category in SENSITIVE_KEYWORDS.items():
            if any(t.startswith(keyword) for t in tokens if t):
                flagged.append({"column": col, "category": category})
                break
    return flagged


def _looks_like_date(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if is_numeric_feature(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    # Plain numbers parse as dates in pandas; require a date-like separator.
    if not sample.str.contains(r"[-/:]").mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.9


def _is_id_candidate(name: str, series: pd.Series, n_rows: int) -> bool:
    non_null = series.dropna()
    if n_rows < 20 or non_null.empty:
        return False
    unique_ratio = non_null.nunique() / len(non_null)
    name_hint = bool(_ID_NAME.search(str(name)))
    if pd.api.types.is_float_dtype(series) and not np.all(np.mod(non_null, 1) == 0):
        return False  # continuous measurements are naturally unique
    if is_numeric_feature(series):
        diffs = np.diff(np.sort(non_null.to_numpy()))
        sequential = unique_ratio == 1.0 and len(diffs) > 0 and np.all(diffs == 1)
        return sequential or (name_hint and unique_ratio > 0.95)
    return unique_ratio > 0.98 or (name_hint and unique_ratio > 0.9)


def _duplicate_columns(df: pd.DataFrame) -> list[dict]:
    """Columns whose content is identical to an earlier column."""
    hashes: dict[int, list[str]] = {}
    for col in df.columns:
        try:
            h = int(pd.util.hash_pandas_object(df[col], index=False).sum())
        except TypeError:
            h = hash(tuple(df[col].astype(str)))
        hashes.setdefault(h, []).append(col)
    duplicates = []
    for cols in hashes.values():
        first = cols[0]
        for other in cols[1:]:
            if df[first].astype(str).equals(df[other].astype(str)):
                duplicates.append({"column": other, "duplicate_of": first})
    return duplicates


def profile_dataset(df: pd.DataFrame, max_corr_columns: int = 30) -> dict:
    """Return a JSON-serialisable profile of ``df``. Nothing is modified."""
    n_rows, n_cols = df.shape
    columns = []
    numeric, categorical, boolean, dates = [], [], [], []
    id_candidates, constant, high_card = [], [], []

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        n_unique = int(s.nunique(dropna=True))
        info = {
            "name": col, "dtype": str(s.dtype), "missing": n_missing,
            "missing_pct": round(100 * n_missing / n_rows, 2) if n_rows else 0.0,
            "unique": n_unique, "flags": [],
        }
        if _looks_like_date(s):
            kind = "datetime"
            dates.append(col)
            info["flags"].append("possible_date")
        elif pd.api.types.is_bool_dtype(s):
            kind = "boolean"
            boolean.append(col)
        elif is_numeric_feature(s):
            kind = "numeric"
            numeric.append(col)
            values = pd.to_numeric(s, errors="coerce")
            if np.isinf(values).any():
                info["flags"].append("contains_infinite")
            # Optional outlier analysis (Tukey fences). Informational only: nothing is removed.
            finite = values[np.isfinite(values)]
            if len(finite) >= 20 and n_unique > 10:
                q1, q3 = finite.quantile(0.25), finite.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    n_out = int(((finite < q1 - 1.5 * iqr) | (finite > q3 + 1.5 * iqr)).sum())
                    info["outliers_iqr"] = n_out
                    info["outliers_pct"] = round(100 * n_out / len(finite), 2)
        else:
            kind = "categorical"
            categorical.append(col)
            if n_unique > HIGH_CARDINALITY_ABS or (n_rows and n_unique / n_rows > HIGH_CARDINALITY_RATIO):
                high_card.append(col)
                info["flags"].append("high_cardinality")
        info["kind"] = kind
        if n_unique <= 1:
            constant.append(col)
            info["flags"].append("constant")
        elif kind != "datetime" and _is_id_candidate(col, s, n_rows):
            id_candidates.append(col)
            info["flags"].append("possible_id")
        if kind != "datetime" and _DATE_NAME.search(str(col)) and "possible_date" not in info["flags"]:
            info["flags"].append("date_like_name")
        columns.append(info)

    duplicate_cols = _duplicate_columns(df)
    dup_rows = int(df.duplicated().sum())
    sensitive = detect_sensitive_columns(df.columns)

    try:
        stats = df.describe(include="all").transpose().reset_index().rename(columns={"index": "column"})
        statistics = to_jsonable(stats)
    except ValueError:
        statistics = []

    correlations = None
    corr_cols = numeric[:max_corr_columns]
    if len(corr_cols) >= 2:
        corr = df[corr_cols].replace([np.inf, -np.inf], np.nan).corr(numeric_only=True)
        correlations = {"columns": list(corr.columns), "matrix": to_jsonable(corr.round(4).values)}

    quality = []
    if dup_rows:
        quality.append(f"{dup_rows} duplicated rows ({100 * dup_rows / n_rows:.1f}%). They are kept unless you remove them.")
    total_missing = int(df.isna().sum().sum())
    if total_missing:
        worst = max(columns, key=lambda c: c["missing"])
        quality.append(f"{total_missing} missing cells in total; most affected column is "
                       f"'{worst['name']}' ({worst['missing_pct']}% missing). Missing values are imputed inside the pipeline.")
    for c in columns:
        if c["missing_pct"] >= 50:
            quality.append(f"Column '{c['name']}' is {c['missing_pct']}% missing; consider excluding it.")
    if constant:
        quality.append(f"Constant columns carry no information: {constant}.")
    if duplicate_cols:
        quality.append("Duplicate columns: " + ", ".join(f"{d['column']} = {d['duplicate_of']}" for d in duplicate_cols) + ".")
    if id_candidates:
        quality.append(f"Possible identifier columns (should usually be excluded from features): {id_candidates}.")
    if high_card:
        quality.append(f"High-cardinality categorical columns: {high_card}. One-hot encoding is capped per feature.")
    if dates:
        quality.append(f"Possible date columns: {dates}. If observations are time-ordered, random splitting "
                       "can leak future information; use the time-based split.")
    if sensitive:
        quality.append("Potentially sensitive or proxy attributes need a fairness review before use: "
                       + ", ".join(f"{s['column']} ({s['category']})" for s in sensitive) + ".")

    suggested = []
    for col in id_candidates:
        suggested.append({"column": col, "reason": "possible identifier"})
    for col in constant:
        suggested.append({"column": col, "reason": "constant column"})
    for d in duplicate_cols:
        suggested.append({"column": d["column"], "reason": f"duplicate of {d['duplicate_of']}"})
    for col in dates:
        suggested.append({"column": col, "reason": "date column (not usable as a raw feature)"})
    seen = set()
    suggested = [s for s in suggested if not (s["column"] in seen or seen.add(s["column"]))]

    return to_jsonable({
        "n_rows": n_rows, "n_columns": n_cols,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_rows": dup_rows,
        "total_missing_cells": total_missing,
        "columns": columns,
        "numeric_columns": numeric, "categorical_columns": categorical,
        "boolean_columns": boolean, "datetime_columns": dates,
        "id_candidates": id_candidates, "constant_columns": constant,
        "duplicate_columns": duplicate_cols, "high_cardinality_columns": high_card,
        "sensitive_columns": sensitive,
        "suggested_exclusions": suggested,
        "preview": df.head(10),
        "statistics": statistics,
        "correlations": correlations,
        "quality_warnings": quality,
    })
