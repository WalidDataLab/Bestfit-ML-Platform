"""Robust reading of user supplied CSV / XLSX files."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_SEPARATORS = [",", ";", "\t", "|"]


class DatasetReadError(ValueError):
    """Raised with a user-readable message when a file cannot be parsed."""


def _sniff_separator(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_SEPARATORS)).delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {sep: first_line.count(sep) for sep in _SEPARATORS}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def read_csv(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = Path(path).read_bytes()
    if not raw.strip():
        raise DatasetReadError("The file is empty.")
    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            text_sample = raw[:65536].decode(encoding, errors="strict" if len(raw) <= 65536 else "ignore")
            raw.decode(encoding)  # full check: fail early on a wrong encoding
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        sep = _sniff_separator(text_sample)
        try:
            df = pd.read_csv(path, sep=sep, encoding=encoding)
        except Exception as exc:  # pandas raises many error types here
            last_error = exc
            continue
        return df, {"encoding": encoding, "separator": sep}
    raise DatasetReadError(f"Could not parse the CSV file: {last_error}")


def read_dataset(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read a CSV or XLSX file and return ``(dataframe, read_info)``."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DatasetReadError(
            f"Unsupported file type '{ext or '(none)'}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    if ext == ".csv":
        df, info = read_csv(path)
    else:
        try:
            # openpyxl only reads cell values; macros / formulas are never executed.
            df = pd.read_excel(path, engine="openpyxl")
        except Exception as exc:
            raise DatasetReadError(f"Could not read the Excel file: {exc}") from exc
        info = {"sheet": "first sheet"}
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise DatasetReadError("The file contains no data rows or no columns.")
    df.columns = _clean_columns(df.columns)
    return df, info


def _clean_columns(columns) -> list[str]:
    """Make column names unique, stripped strings."""
    seen: dict[str, int] = {}
    cleaned = []
    for i, col in enumerate(columns):
        name = str(col).strip() or f"column_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    return cleaned
