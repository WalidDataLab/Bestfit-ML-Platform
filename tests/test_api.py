import io

import numpy as np
import pandas as pd
import pytest

from conftest import FAST_CLS, csv_bytes, make_classification_df, train, upload


# ------------------------------ uploads ------------------------------------- #
def test_csv_upload_and_profile(client, cls_df):
    dataset = upload(client, cls_df, "my data (v1).csv")
    assert dataset["n_rows"] == 300 and dataset["n_columns"] == 7
    assert dataset["original_filename"] == "my_data_v1_.csv"  # sanitised
    assert {s["column"] for s in dataset["suggested_exclusions"]} == {"customer_id", "constant"}
    profile = client.get(f"/api/datasets/{dataset['id']}/profile").json()
    assert profile["n_rows"] == 300 and len(profile["preview"]) == 10 and profile["statistics"]
    assert any(d["id"] == dataset["id"] for d in client.get("/api/datasets").json())
    assert client.get(f"/api/datasets/{dataset['id']}").json()["file_size_bytes"] > 0


def test_excel_upload(client, reg_experiment):
    dataset = reg_experiment["dataset"]
    assert dataset["original_filename"] == "rent.xlsx" and dataset["n_rows"] == 300


@pytest.mark.parametrize("filename,payload,status", [
    ("model.joblib", b"\x80\x04", 400),            # serialised models are never accepted
    ("script.py", b"print('x')", 400),
    ("empty.csv", b"", 400),
    ("broken.xlsx", b"not really excel", 422),
    ("big.csv", b"a,b\n" + b"1,2\n" * 600_000, 413),  # above the 2 MB test limit
], ids=["joblib", "python", "empty", "broken-xlsx", "too-large"])
def test_invalid_uploads(client, filename, payload, status):
    response = client.post("/api/datasets/upload", files={"file": (filename, payload)})
    assert response.status_code == status, response.text
    assert response.json()["detail"]


def test_path_traversal_is_neutralised(client, cls_df):
    response = client.post("/api/datasets/upload", files={"file": ("../../../etc/passwd.csv", csv_bytes(cls_df))})
    assert response.status_code == 201
    assert response.json()["original_filename"] == "passwd.csv"
    assert client.get("/api/datasets/..%2F..%2Fsecret").status_code == 404
    assert client.get("/api/models/not-a-valid-id").status_code == 404


# ------------------------------ target -------------------------------------- #
def test_target_selection(client, cls_df):
    dataset = upload(client, cls_df)
    analysis = client.post(f"/api/datasets/{dataset['id']}/target", json={"target": "churned"}).json()
    assert analysis["problem_type"] == "classification" and analysis["task"] == "binary"
    assert analysis["suggested_positive_class"] == "yes" and "leak" in analysis["leakage_explanation"].lower()
    assert sum(d["count"] for d in analysis["distribution"]) == 300
    assert client.get(f"/api/datasets/{dataset['id']}").json()["selected_target"] == "churned"
    override = client.post(f"/api/datasets/{dataset['id']}/target", json={"target": "age", "problem_type": "classification"})
    assert override.json()["problem_type"] == "classification" and override.json()["detected_problem_type"] == "regression"
    assert client.post(f"/api/datasets/{dataset['id']}/target", json={"target": "nope"}).status_code == 422
    patched = client.patch(f"/api/datasets/{dataset['id']}", json={"excluded_columns": ["customer_id"]})
    assert patched.json()["excluded_columns"] == ["customer_id"]
    assert client.patch(f"/api/datasets/{dataset['id']}", json={"excluded_columns": ["age"]}).status_code == 422  # target


# ------------------------------ training ------------------------------------ #
def test_training_results(cls_experiment, client):
    results = cls_experiment["results"]
    assert results["status"] == "completed" and results["summary"]["n_completed"] == 3
    assert results["excluded_columns"] == ["customer_id", "constant"]
    assert any("suggestions were applied" in n for n in results["notes"])
    selected = results["selection"]["selected_run_id"]
    assert selected in {r["run_id"] for r in results["runs"]}
    run = next(r for r in results["runs"] if r["run_id"] == selected)
    assert run["details"]["curves"]["roc"] and run["details"]["cost_analysis"]["optimal_threshold"]
    assert run["validation"]["expected_cost"] is not None
    report = client.get(f"/api/experiments/{results['experiment_id']}/report")
    assert report.status_code == 200 and "(selected)" in report.text
    slim = client.get(f"/api/experiments/{results['experiment_id']}/results", params={"include_details": False}).json()
    assert "details" not in slim["runs"][0]


def test_training_validation_errors(client, cls_experiment):
    dataset_id = cls_experiment["dataset"]["id"]
    bad_split = client.post(f"/api/datasets/{dataset_id}/train", json={"train_size": 0.9})
    assert bad_split.status_code == 422
    bad_column = client.post(f"/api/datasets/{dataset_id}/train", json={"exclude_columns": ["ghost"]})
    assert bad_column.status_code == 422
    # Errors inside the job are reported on the experiment instead of being lost.
    response = client.post(f"/api/datasets/{dataset_id}/train", json={"algorithms": ["ridge"]})
    experiment = client.get(f"/api/experiments/{response.json()['id']}").json()
    assert experiment["status"] == "failed" and "Unknown or unsuitable" in experiment["error"]
    assert client.get(f"/api/experiments/{experiment['id']}/results").status_code == 409


def test_rerank_does_not_retrain(client, cls_experiment):
    experiment_id = cls_experiment["results"]["experiment_id"]
    body = {"basis": "cv", "weights": {"performance": 0.6, "training_speed": 0.1, "inference_speed": 0.15,
                                        "memory": 0.1, "model_size": 0.05}}
    ranking = client.post(f"/api/experiments/{experiment_id}/rerank", json=body).json()
    assert len(ranking["ranking"]) == 3 and "Σ" in ranking["formula"]
    assert ranking["ranking"][0]["score"] >= ranking["ranking"][-1]["score"]
    assert client.post(f"/api/experiments/{experiment_id}/rerank", json={"weights": {"speed": 1}}).status_code == 422


def test_explain_endpoint(client, cls_experiment):
    experiment_id = cls_experiment["results"]["experiment_id"]
    explanation = client.get(f"/api/experiments/{experiment_id}/explain").json()
    assert explanation["permutation_importance"]["features"] and explanation["selected"] is True
    assert explanation["shap"]["available"] is False


# ------------------------------ registry ------------------------------------ #
def test_model_registry_lifecycle(client, cls_experiment):
    model = cls_experiment["model"]
    assert model["version"] == 1 and model["is_active"] is True
    assert model["test_results"]["f1_macro"] is not None and model["test_results"]["n_test_samples"] == 45
    assert [f["name"] for f in model["feature_schema"]] == ["age", "income", "city", "segment"]
    assert model["selection_reason"] and model["sha256"]
    experiment_id = cls_experiment["results"]["experiment_id"]

    second = client.post(f"/api/experiments/{experiment_id}/select-model",
                         json={"activate": False, "use_cost_optimal_threshold": True}).json()
    assert second["model"]["version"] == 2 and second["model"]["id"] != model["id"]  # versioned, not overwritten
    assert any("already been used" in n for n in second["notes"])
    assert second["model"]["is_active"] is False
    listed = client.get("/api/models", params={"dataset_id": model["dataset_id"]}).json()
    assert {m["version"] for m in listed} >= {1, 2}

    second_id = second["model"]["id"]
    assert client.post(f"/api/models/{second_id}/activate").json()["is_active"] is True
    assert client.get(f"/api/models/{model['id']}").json()["is_active"] is False  # one active model per dataset
    assert client.post(f"/api/models/{model['id']}/activate").json()["is_active"] is True
    assert client.delete(f"/api/models/{second_id}").status_code == 400  # confirmation required
    assert client.delete(f"/api/models/{second_id}", params={"confirm": True}).json()["deleted"] is True
    assert client.get(f"/api/models/{second_id}").status_code == 404


# ------------------------------ predictions --------------------------------- #
RECORD = {"age": 28, "income": 31.5, "city": "Nice", "segment": "a"}


def test_single_prediction_classification(client, cls_experiment):
    model = cls_experiment["model"]
    response = client.post(f"/api/models/{model['id']}/predict", json={"record": RECORD})
    assert response.status_code == 200, response.text
    body = response.json()
    prediction = body["predictions"][0]
    assert prediction["predicted_class"] in {"yes", "no"}
    assert body["model_version"] == 1 and "not guarantees" in body["caveat"]
    if prediction["probabilities"]:
        assert sum(prediction["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
        assert body["decision_threshold"] == 0.5


def test_prediction_input_validation(client, cls_experiment):
    url = f"/api/models/{cls_experiment['model']['id']}/predict"
    missing = client.post(url, json={"record": {"age": 30}})
    assert missing.status_code == 422 and "missing required feature" in str(missing.json())
    not_numeric = client.post(url, json={"record": {**RECORD, "age": "old"}})
    assert not_numeric.status_code == 422 and "must be numeric" in str(not_numeric.json())
    extra = client.post(url, json={"record": {**RECORD, "customer_id": 7, "city": "Atlantis", "income": None}})
    assert extra.status_code == 200
    warnings = " ".join(extra.json()["warnings"])
    assert "Unexpected feature" in warnings and "not seen in training" in warnings and "missing in 1 record" in warnings
    assert client.post(url, json={"record": {**RECORD, "customer_id": 7}, "strict": True}).status_code == 422
    assert client.post(url, json={}).status_code == 422


def test_inactive_model_cannot_predict(client, cls_experiment):
    model_id = cls_experiment["model"]["id"]
    client.post(f"/api/models/{model_id}/deactivate")
    assert client.post(f"/api/models/{model_id}/predict", json={"record": RECORD}).status_code == 409
    client.post(f"/api/models/{model_id}/activate")
    assert client.post(f"/api/models/{model_id}/predict", json={"record": RECORD}).status_code == 200


def test_batch_prediction_and_csv_export(client, cls_experiment):
    model = cls_experiment["model"]
    batch = make_classification_df(40, seed=9).drop(columns=["churned"])
    url = f"/api/models/{model['id']}/predict-batch"
    as_json = client.post(url, files={"file": ("new.csv", csv_bytes(batch))})
    assert as_json.status_code == 200 and as_json.json()["n_records"] == 40
    as_csv = client.post(url, params={"output": "csv"}, files={"file": ("new.csv", csv_bytes(batch))})
    assert as_csv.headers["content-type"].startswith("text/csv")
    exported = pd.read_csv(io.StringIO(as_csv.text))
    assert len(exported) == 40 and "predicted_churned" in exported.columns
    incomplete = client.post(url, files={"file": ("new.csv", csv_bytes(batch.drop(columns=["age"])))})
    assert incomplete.status_code == 422 and "age" in str(incomplete.json())


def test_regression_prediction(client, reg_experiment):
    model = reg_experiment["model"]
    assert model["problem_type"] == "regression" and model["test_results"]["r2"] > 0.8
    response = client.post(f"/api/models/{model['id']}/predict",
                           json={"records": [{"surface": 50, "rooms": 2, "district": "north"},
                                             {"surface": 120, "rooms": 4, "district": "west"}]})
    body = response.json()
    assert response.status_code == 200 and body["n_records"] == 2 and body["output_unit"] == "EUR"
    small, large = (p["prediction"] for p in body["predictions"])
    assert 300 < small < large < 1600 and body["predictions"][0]["unit"] == "EUR"


# ------------------------------ misc ---------------------------------------- #
def test_system_endpoints(client, cls_experiment):
    assert client.get("/api/health").json()["status"] == "ok"
    stats = client.get("/api/stats").json()
    assert stats["datasets"] >= 1 and stats["active_models"] >= 1 and stats["recent_experiments"]
    algos = client.get("/api/algorithms").json()
    assert len(algos["classification"]) == 9 and len(algos["regression"]) == 10
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200
    assert client.get("/api/system/info").json()["environment"]["python_version"]


def test_delete_dataset(client, cls_df):
    dataset = upload(client, cls_df)
    results = train(client, dataset["id"], target="churned", algorithms=["decision_tree"], cv_folds=3)
    client.post(f"/api/experiments/{results['experiment_id']}/select-model", json={})
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 409  # has a registered model
    deleted = client.delete(f"/api/datasets/{dataset['id']}", params={"force": True}).json()
    assert deleted["deleted_models"] == 1 and deleted["deleted_experiments"] == 1
    assert client.get(f"/api/datasets/{dataset['id']}").status_code == 404
    assert client.get(f"/api/experiments/{results['experiment_id']}").status_code == 404


def test_api_key_protection(client, monkeypatch):
    from backend.app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "api_key", "secret")
    assert client.get("/api/datasets").status_code == 401
    assert client.get("/api/datasets", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/health").status_code == 200
