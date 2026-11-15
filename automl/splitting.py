"""Train / validation / test splitting and cross-validation folds."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, train_test_split


def make_splits(y: pd.Series, problem_type: str, train_size: float, validation_size: float, test_size: float,
                random_state: int = 42, time_values: pd.Series | None = None) -> tuple[dict, list[str]]:
    """Return positional index arrays ``{"train", "validation", "test"}`` plus notes."""
    n = len(y)
    notes: list[str] = []
    if n < 30:
        raise ValueError(f"Only {n} usable rows; at least 30 are required to split and cross-validate.")
    idx = np.arange(n)

    if time_values is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(time_values, errors="coerce")
        order = np.argsort(parsed.to_numpy(), kind="stable") if parsed.notna().any() \
            else np.argsort(time_values.to_numpy(), kind="stable")
        n_train = int(round(n * train_size))
        n_val = int(round(n * validation_size))
        notes.append("Time-based split: the oldest rows are used for training, the next block for "
                     "validation and the most recent rows for testing.")
        return {"train": order[:n_train], "validation": order[n_train:n_train + n_val],
                "test": order[n_train + n_val:]}, notes

    def _stratify(labels: pd.Series, min_count: int = 2):
        if problem_type != "classification":
            return None
        if labels.value_counts().min() < min_count:
            notes.append("Stratified splitting was not possible because some classes are too rare; "
                         "a plain random split was used instead.")
            return None
        return labels

    y_arr = y.reset_index(drop=True)
    strat = _stratify(y_arr, min_count=3)
    train_val, test = train_test_split(idx, test_size=test_size, random_state=random_state,
                                       stratify=strat if strat is None else strat.to_numpy())
    rel_val = validation_size / (train_size + validation_size)
    strat2 = _stratify(y_arr.iloc[train_val]) if strat is not None else None
    train, val = train_test_split(train_val, test_size=rel_val, random_state=random_state,
                                  stratify=strat2 if strat2 is None else strat2.to_numpy())
    if problem_type == "classification" and strat is not None and strat2 is not None:
        notes.append("Stratified split: class proportions are preserved in train, validation and test.")
    return {"train": np.sort(train), "validation": np.sort(val), "test": np.sort(test)}, list(dict.fromkeys(notes))


def make_cv(y_train: pd.Series, problem_type: str, n_folds: int, random_state: int,
            time_ordered: bool = False) -> tuple[object, str, int]:
    """Return ``(splitter, description, n_folds_used)`` for the training set."""
    if time_ordered:
        return TimeSeriesSplit(n_splits=n_folds), f"TimeSeriesSplit ({n_folds} expanding folds)", n_folds
    if problem_type == "classification":
        smallest = int(y_train.value_counts().min())
        if smallest >= 2:
            folds = min(n_folds, smallest)
            desc = f"Stratified {folds}-fold"
            if folds < n_folds:
                desc += f" (reduced from {n_folds}: smallest class has {smallest} training samples)"
            return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state), desc, folds
        return (KFold(n_splits=n_folds, shuffle=True, random_state=random_state),
                f"{n_folds}-fold (not stratified: a class has a single training sample)", n_folds)
    return KFold(n_splits=n_folds, shuffle=True, random_state=random_state), f"{n_folds}-fold", n_folds
