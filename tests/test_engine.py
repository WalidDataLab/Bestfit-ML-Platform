import json

import joblib
import numpy as np
import pandas as pd
import pytest

from automl import benchmarking as bench
from automl.classification import CLASSIFIERS
from automl.config import TrainingConfig
from automl.evaluation import classification_metrics, regression_metrics
from automl.explainability import explain_model
from automl.model_selection import rank_models
from automl.preprocessing import build_pipeline
from automl.registry import ModelRegistry, RegistryError
from automl.regression import REGRESSORS
from automl.training import finalize_model, load_split_frames, run_experiment

from conftest import FAST_CLS, FAST_REG


# ------------------------------ metrics ------------------------------------ #
def test_binary_metrics_use_the_positive_class():
    y_true = ["yes", "yes", "yes", "no", "no", "no", "no", "no"]
    y_pred = ["yes", "yes", "no", "yes", "no", "no", "no", "no"]
    proba = np.array([[0.1, 0.9], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.95, 0.05]])
    m = classification_metrics(y_true, y_pred, {"classes": ["no", "yes"], "proba": proba, "decision": None}, "yes")
    assert m["counts"] == {"tp": 2, "fp": 1, "tn": 4, "fn": 1}
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-5) and m["recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert m["specificity"] == pytest.approx(0.8) and m["accuracy"] == pytest.approx(0.75)
    assert m["roc_auc"] == pytest.approx(14 / 15, abs=1e-5)
    assert m["confusion_matrix"]["matrix"] == [[4, 1], [1, 2]]
    flipped = classification_metrics(y_true, y_pred, {"classes": ["no", "yes"], "proba": proba, "decision": None}, "no")
    assert flipped["recall"] == pytest.approx(0.8)


def test_multiclass_and_regression_metrics():
    y = ["a", "b", "c", "a", "b", "c"]
    pred = ["a", "b", "c", "a", "c", "b"]
    proba = np.eye(3)[[0, 1, 2, 0, 2, 1]] * 0.8 + 0.2 / 3
    m = classification_metrics(y, pred, {"classes": ["a", "b", "c"], "proba": proba, "decision": None})
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-5) and m["f1"] == m["f1_macro"]
    assert m["f1_micro"] == pytest.approx(m["accuracy"]) and m["roc_auc"] is not None
    r = regression_metrics([1, 2, 3, 4], [1, 2, 3, 8])
    assert r["mae"] == 1.0 and r["mse"] == 4.0 and r["rmse"] == 2.0 and r["median_ae"] == 0.0


# --------------------------- benchmarking ----------------------------------- #
def test_benchmark_measurements_are_real(cls_df):
    X, y = cls_df[["age", "income", "city"]], cls_df["churned"]
    pipe = build_pipeline(X, CLASSIFIERS["random_forest"], TrainingConfig(target="churned"))
    fit = bench.measure_fit(pipe, X, y)
    assert fit["train_time_s"] > 0 and fit["memory_peak_mb"] >= fit["memory_before_mb"] > 0
    latency = bench.measure_latency(pipe, X, n_single=5, n_batch_repeats=2)
    assert latency["single_latency_median_ms"] > 0 and latency["predictions_per_second"] > 0
    sizes = bench.serialized_sizes(pipe)
    assert sizes["pipeline_size_bytes"] > 10_000
    assert sizes["estimator_size_mb"] > sizes["preprocessor_size_mb"] > 0
    env = bench.environment_info()
    assert env["python_version"] and env["scikit_learn_version"] and env["ram_total_gb"] > 0


# ------------------------------ training ------------------------------------ #
@pytest.fixture(scope="module")
def cls_result(cls_df, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("cls")
    config = TrainingConfig(target="churned", exclude_columns=["customer_id", "constant"], algorithms=FAST_CLS,
                            cv_folds=3, tuning={"enabled": True, "n_iter": 2, "cv_folds": 2})
    return run_experiment(cls_df, config, workdir), workdir


def test_classification_experiment(cls_result, cls_df):
    result, workdir = cls_result
    assert result["problem_type"] == "classification" and result["task"] == "binary"
    assert result["positive_class"] == "yes" and "customer_id" not in result["features"]
    assert result["summary"]["n_completed"] == 4  # 3 baselines + 1 tuned
    split = result["split"]
    assert split["n_train"] + split["n_validation"] + split["n_test"] == len(cls_df)
    for run in result["runs"]:
        assert run["status"] == "completed"
        assert 0 <= run["validation"]["f1_macro"] <= 1
        assert run["cv"]["metrics"]["f1_macro"]["n_folds"] == 3
        assert run["benchmark"]["train_time_s"] > 0 and run["benchmark"]["model_size_mb"] > 0
        assert "test" not in run  # the test set is never evaluated during benchmarking
        assert (workdir / run["artifact"]).is_file()
    tuned = next(r for r in result["runs"] if r["tuned"])
    assert tuned["tuning"]["tuning_duration_s"] > 0 and "improvement" in tuned["tuning"]
    json.dumps(result)  # must be JSON serialisable


def test_selection_follows_primary_metric(cls_result):
    result, _ = cls_result
    selection = result["selection"]
    best = max((r for r in result["runs"]), key=lambda r: r["cv"]["metrics"]["f1_macro"]["mean"])
    assert selection["selected_run_id"] == best["run_id"]
    assert best["name"] in selection["explanation"]["summary"]
    assert "universally" in selection["explanation"]["disclaimer"]


def test_weights_and_quality_gate_change_ranking(cls_result):
    runs = cls_result[0]["runs"]
    fast = rank_models(runs, "f1_macro", {"basis": "cv", "weights": {"performance": 0.0, "inference_speed": 1.0}})
    fastest = min(runs, key=lambda r: r["benchmark"]["single_latency_median_ms"])
    assert fast["selected_run_id"] == fastest["run_id"]
    for row in fast["ranking"]:
        assert all(0.0 <= v <= 1.0 for v in row["normalized"].values())
    assert abs(sum(fast["weights"].values()) - 1.0) < 1e-9
    gated = rank_models(runs, "f1_macro", {"basis": "validation", "min_primary_score": 1.01, "weights": {"performance": 1}})
    assert gated["selected_run_id"] is None and len(gated["excluded"]) == len(runs)


def test_regression_experiment_and_finalize(reg_df, tmp_path):
    config = TrainingConfig(target="rent", algorithms=FAST_REG, cv_folds=3, primary_metric="mae")
    result = run_experiment(reg_df, config, tmp_path)
    assert result["problem_type"] == "regression" and result["classes"] is None
    ranked = [r for r in sorted(result["runs"], key=lambda r: r["rank"])]
    maes = [r["cv"]["metrics"]["mae"]["mean"] for r in ranked]
    assert maes == sorted(maes)  # lower MAE ranks first
    run = ranked[0]
    final = finalize_model(reg_df, result["resolved_config"], tmp_path, run)
    assert final["test_results"]["r2"] > 0.8 and final["fitted_on"] == "train + validation"
    assert final["n_fit_samples"] == result["split"]["n_train"] + result["split"]["n_validation"]


def test_failed_and_skipped_models_are_reported(cls_df, tmp_path, monkeypatch):
    def boom(**_):
        raise RuntimeError("synthetic failure")
    broken = CLASSIFIERS["knn"].__class__(key="knn", name="K-Nearest Neighbors", factory=boom, family="neighbors")
    monkeypatch.setitem(CLASSIFIERS, "knn", broken)
    config = TrainingConfig(target="churned", algorithms=["knn", "decision_tree"], cv_folds=3)
    result = run_experiment(cls_df, config, tmp_path)
    failed = next(r for r in result["runs"] if r["algorithm"] == "knn")
    assert failed["status"] == "failed" and "synthetic failure" in failed["error"]
    assert any(e["name"] == "K-Nearest Neighbors" for e in result["selection"]["excluded"])
    assert result["selection"]["selected_run_id"] == next(r for r in result["runs"] if r["algorithm"] == "decision_tree")["run_id"]

    budget = TrainingConfig(target="churned", algorithms=["decision_tree"], cv_folds=3, time_budget_seconds=1e-9)
    skipped = run_experiment(cls_df, budget, tmp_path / "b")
    assert skipped["runs"][0]["status"] == "skipped" and "time budget" in skipped["runs"][0]["error"]


def test_multiclass_and_dropped_rows_are_reported(multi_df, tmp_path):
    df = multi_df.copy()
    df.loc[:4, "species"] = np.nan
    result = run_experiment(df, TrainingConfig(target="species", algorithms=["logistic_regression", "svm"], cv_folds=3),
                            tmp_path)
    assert result["task"] == "multiclass" and result["classes"] == ["0", "1", "2"]
    assert any("5 rows were removed" in n for n in result["notes"])
    svm = next(r for r in result["runs"] if r["algorithm"] == "svm")
    assert svm["status"] == "completed" and svm["validation"]["probabilities_available"] is False
    assert svm["validation"]["roc_auc"] is None  # not invented when probabilities are unavailable


def test_unknown_algorithm_and_metric(cls_df, tmp_path):
    with pytest.raises(ValueError, match="Unknown or unsuitable"):
        run_experiment(cls_df, TrainingConfig(target="churned", algorithms=["ridge"]), tmp_path)
    with pytest.raises(ValueError, match="primary_metric"):
        run_experiment(cls_df, TrainingConfig(target="churned", primary_metric="rmse"), tmp_path)


# --------------------------- explainability --------------------------------- #
def test_explainability(cls_result, cls_df):
    result, workdir = cls_result
    frames = load_split_frames(cls_df, result["resolved_config"], workdir)
    for key, expect in (("decision_tree", "native_importance"), ("logistic_regression", "coefficients")):
        run = next(r for r in result["runs"] if r["algorithm"] == key and not r["tuned"])
        pipe = joblib.load(workdir / run["artifact"])
        exp = explain_model(pipe, frames["X_val"], frames["y_val"], "classification", "f1_macro", "yes", n_repeats=2)
        assert len(exp["permutation_importance"]["features"]) == frames["X_val"].shape[1]
        assert exp[expect]["features"]
        assert any("causal" in text for text in exp["limitations"])
        assert any(s["column"] == "age" for s in exp["sensitive_features"])


# ------------------------------ registry ------------------------------------ #
def test_registry_save_load_and_integrity(tmp_path, reg_df):
    X, y = reg_df.drop(columns="rent"), reg_df["rent"]
    pipe = build_pipeline(X, REGRESSORS["ridge"], TrainingConfig(target="rent")).fit(X, y)
    registry = ModelRegistry(tmp_path / "models")
    ds, mid = "a" * 32, "b" * 32
    saved = registry.save(ds, mid, pipe, {"model_name": "rent"}, {"validation": {"r2": 0.9}})
    assert (tmp_path / "models" / ds / mid / "metadata.json").is_file()
    loaded = registry.load(ds, mid, expected_sha256=saved["sha256"])
    assert np.allclose(loaded.predict(X.head()), pipe.predict(X.head()))
    assert registry.read_json(ds, mid, "metrics.json")["validation"]["r2"] == 0.9
    with pytest.raises(RegistryError, match="never overwritten"):
        registry.save(ds, mid, pipe, {}, {})
    with pytest.raises(RegistryError):
        registry.model_dir("../../etc", mid)
    (tmp_path / "models" / ds / mid / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(RegistryError, match="checksum"):
        registry.load(ds, mid, expected_sha256=saved["sha256"])
