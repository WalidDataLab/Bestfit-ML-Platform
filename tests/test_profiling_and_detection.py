import numpy as np
import pandas as pd

from automl.data_io import DatasetReadError, read_dataset
from automl.dataset_profiler import profile_dataset
from automl.problem_detection import analyse_target, detect_problem_type

import pytest


def test_profile_detects_quality_issues(cls_df):
    df = pd.concat([cls_df, cls_df.head(5)], ignore_index=True)
    df["income_copy"] = df["income"]
    df["signup_date"] = pd.date_range("2024-01-01", periods=len(df)).strftime("%Y-%m-%d")
    profile = profile_dataset(df)
    assert profile["n_rows"] == len(df) and profile["n_columns"] == df.shape[1]
    assert profile["duplicate_rows"] == 0  # the date column makes rows unique
    assert profile_dataset(df.drop(columns="signup_date"))["duplicate_rows"] == 5
    assert "constant" in profile["constant_columns"]
    assert {"column": "income_copy", "duplicate_of": "income"} in profile["duplicate_columns"]
    assert "signup_date" in profile["datetime_columns"]
    assert "city" in profile["categorical_columns"] and "age" in profile["numeric_columns"]
    assert len(profile["preview"]) == 10
    assert any(c["name"] == "income" and c["missing"] > 0 for c in profile["columns"])
    assert any(s["column"] == "age" for s in profile["sensitive_columns"])


def test_profile_id_and_high_cardinality(cls_df):
    df = cls_df.copy()
    df["token"] = [f"tok_{i}" for i in range(len(df))]
    profile = profile_dataset(df)
    assert "customer_id" in profile["id_candidates"]
    assert "token" in profile["high_cardinality_columns"]
    suggested = {s["column"] for s in profile["suggested_exclusions"]}
    assert {"customer_id", "constant"} <= suggested


def test_classification_detection(cls_df, multi_df):
    assert detect_problem_type(cls_df["churned"])["problem_type"] == "classification"
    assert detect_problem_type(multi_df["species"])["problem_type"] == "classification"
    assert detect_problem_type(pd.Series([0, 1] * 50, name="default"))["problem_type"] == "classification"


def test_regression_detection(reg_df):
    assert detect_problem_type(reg_df["rent"])["problem_type"] == "regression"
    # Integer target with many distinct values must not be mistaken for classes.
    ages = pd.Series(np.random.default_rng(0).integers(0, 5000, 400), name="price")
    assert detect_problem_type(ages)["problem_type"] == "regression"


def test_target_analysis_reports_imbalance_and_override(cls_df, reg_df):
    df = cls_df.copy()
    df["rare"] = np.where(np.arange(len(df)) < 12, "pos", "neg")
    analysis = analyse_target(df, "rare")
    assert analysis["task"] == "binary" and analysis["n_classes"] == 2
    assert analysis["imbalance"]["minority_class"] == "pos"
    assert any("imbalance" in w.lower() for w in analysis["warnings"])
    override = analyse_target(reg_df, "rooms", problem_type="regression")
    assert override["problem_type"] == "regression" and override["detected_problem_type"] == "classification"
    with pytest.raises(ValueError):
        analyse_target(df, "does_not_exist")


def test_read_csv_separator_and_encoding(tmp_path):
    path = tmp_path / "latin.csv"
    path.write_bytes("nom;ville;prix\nRené;Orléans;10,5\nZoë;Besançon;7\n".encode("latin-1"))
    df, info = read_dataset(path)
    assert list(df.columns) == ["nom", "ville", "prix"] and info["separator"] == ";"
    assert df.loc[0, "ville"] == "Orléans"


def test_unreadable_files(tmp_path):
    bad_excel = tmp_path / "broken.xlsx"
    bad_excel.write_bytes(b"this is not an excel file")
    with pytest.raises(DatasetReadError):
        read_dataset(bad_excel)
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(DatasetReadError):
        read_dataset(empty)
    with pytest.raises(DatasetReadError):
        read_dataset(tmp_path / "model.joblib")
