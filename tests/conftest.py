"""Shared fixtures. Storage and database are redirected to a temporary directory."""
import io
import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="automl_tests_")
os.environ["AUTOML_STORAGE_DIR"] = _TMP
os.environ["AUTOML_DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["AUTOML_MAX_UPLOAD_MB"] = "2"
os.environ.pop("AUTOML_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

FAST_CLS = ["logistic_regression", "decision_tree", "hist_gradient_boosting"]
FAST_REG = ["linear_regression", "ridge", "decision_tree"]


def make_classification_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Small synthetic binary dataset with missing values, a category, an ID and a constant column."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": np.arange(1000, 1000 + n),
        "age": rng.integers(18, 70, n).astype(float),
        "income": rng.normal(50, 15, n).round(2),
        "city": rng.choice(["Lyon", "Paris", "Nice"], n),
        "segment": rng.choice(["a", "b", None], n, p=[0.5, 0.4, 0.1]),
        "constant": 1,
    })
    df.loc[rng.choice(n, 20, replace=False), "income"] = np.nan
    signal = (df["age"] < 35).astype(int) + (df["income"].fillna(50) < 45).astype(int) + (df["city"] == "Nice")
    df["churned"] = np.where(signal + rng.normal(0, 0.5, n) > 1.2, "yes", "no")
    return df


def make_regression_df(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "surface": rng.uniform(20, 150, n).round(1),
        "rooms": rng.integers(1, 6, n),
        "district": rng.choice(["north", "south", "east", "west"], n),
    })
    bonus = df["district"].map({"north": 10, "south": 0, "east": 5, "west": -5})
    df["rent"] = (8.5 * df["surface"] + 40 * df["rooms"] + bonus + rng.normal(0, 25, n)).round(2)
    return df


def make_multiclass_df(n: int = 300, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    label = np.where(x1 + x2 > 0.7, 2, np.where(x1 - x2 > 0.3, 1, 0))
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": rng.normal(0, 1, n), "species": label})


@pytest.fixture(scope="session")
def cls_df():
    return make_classification_df()


@pytest.fixture(scope="session")
def reg_df():
    return make_regression_df()


@pytest.fixture(scope="session")
def multi_df():
    return make_multiclass_df()


@pytest.fixture(scope="session")
def client():
    from backend.app.main import app
    with TestClient(app) as test_client:
        yield test_client


def csv_bytes(df: pd.DataFrame, **kwargs) -> bytes:
    return df.to_csv(index=False, **kwargs).encode(kwargs.pop("encoding", "utf-8"))


def xlsx_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False)
    return buffer.getvalue()


def upload(client, df: pd.DataFrame, filename: str = "data.csv") -> dict:
    payload = xlsx_bytes(df) if filename.endswith(".xlsx") else csv_bytes(df)
    response = client.post("/api/datasets/upload", files={"file": (filename, payload)})
    assert response.status_code == 201, response.text
    return response.json()


def train(client, dataset_id: str, **config) -> dict:
    """Start an experiment and return its results (TestClient runs background jobs synchronously)."""
    response = client.post(f"/api/datasets/{dataset_id}/train", json=config)
    assert response.status_code == 202, response.text
    experiment_id = response.json()["id"]
    status = client.get(f"/api/experiments/{experiment_id}").json()
    assert status["status"] == "completed", status
    results = client.get(f"/api/experiments/{experiment_id}/results")
    assert results.status_code == 200, results.text
    return results.json()


@pytest.fixture(scope="session")
def cls_experiment(client, cls_df):
    """One classification experiment + registered model shared by several API tests."""
    dataset = upload(client, cls_df, "churn.csv")
    client.post(f"/api/datasets/{dataset['id']}/target", json={"target": "churned"})
    results = train(client, dataset["id"], algorithms=FAST_CLS, cv_folds=3, positive_class="yes",
                    cost={"enabled": True, "false_negative_cost": 5, "false_positive_cost": 1})
    registered = client.post(f"/api/experiments/{results['experiment_id']}/select-model", json={})
    assert registered.status_code == 201, registered.text
    return {"dataset": dataset, "results": results, "model": registered.json()["model"]}


@pytest.fixture(scope="session")
def reg_experiment(client, reg_df):
    dataset = upload(client, reg_df, "rent.xlsx")
    results = train(client, dataset["id"], target="rent", algorithms=FAST_REG, cv_folds=3, output_unit="EUR")
    registered = client.post(f"/api/experiments/{results['experiment_id']}/select-model", json={})
    assert registered.status_code == 201, registered.text
    return {"dataset": dataset, "results": results, "model": registered.json()["model"]}
