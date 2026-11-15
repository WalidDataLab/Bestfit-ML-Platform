import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from automl.classification import CLASSIFIERS
from automl.config import TrainingConfig
from automl.preprocessing import build_feature_schema, build_pipeline, build_preprocessor, preprocessing_summary
from automl.regression import REGRESSORS
from automl.splitting import make_cv, make_splits

CONFIG = TrainingConfig(target="y")


def _frame():
    return pd.DataFrame({"num": [1.0, 2.0, np.nan, 4.0, np.inf, 6.0],
                         "cat": ["a", "b", None, "a", "b", "a"],
                         "flag": [True, False, True, True, False, True]})


def test_missing_and_infinite_values_are_imputed_from_training_data():
    X = _frame()
    pre = build_preprocessor(X, CLASSIFIERS["logistic_regression"]).fit(X.iloc[:4])
    out = pre.transform(X)
    out = out.toarray() if sparse.issparse(out) else out
    assert np.isfinite(out).all()
    imputer = pre.named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.statistics_[0] == 2.0  # median of the 3 known training values 1, 2, 4 (not of all rows)


def test_scaling_only_where_needed():
    X = _frame()
    tree = build_preprocessor(X, CLASSIFIERS["random_forest"])
    knn = build_preprocessor(X, CLASSIFIERS["knn"])
    assert "scaler" in knn.transformers[0][1].named_steps
    assert "scaler" not in tree.transformers[0][1].named_steps
    summary = preprocessing_summary(X, CLASSIFIERS["random_forest"], CONFIG)
    assert any("no scaling" in step for group in summary for step in group["steps"])


def test_unseen_categories_do_not_break_prediction():
    X = _frame().fillna({"num": 0}).replace([np.inf], 5.0)
    y = pd.Series(["p", "n", "p", "n", "p", "n"])
    pipe = build_pipeline(X, CLASSIFIERS["decision_tree"], CONFIG).fit(X, y)
    new = pd.DataFrame({"num": [3.0], "cat": ["never_seen"], "flag": [False]})
    assert pipe.predict(new)[0] in {"p", "n"}


def test_dense_output_for_models_that_need_it():
    X = _frame()
    dense = build_preprocessor(X, REGRESSORS["hist_gradient_boosting"]).fit_transform(X)
    assert not sparse.issparse(dense)


def test_high_cardinality_is_capped():
    X = pd.DataFrame({"cat": [f"c{i % 80}" for i in range(400)], "num": np.arange(400.0)})
    pre = build_preprocessor(X, CLASSIFIERS["logistic_regression"], max_categories=10).fit(X)
    assert len(pre.get_feature_names_out()) <= 11


def test_feature_schema(cls_df):
    schema = {f["name"]: f for f in build_feature_schema(cls_df[["age", "city", "segment"]])}
    assert schema["age"]["kind"] == "numeric" and schema["age"]["min"] >= 18
    assert schema["city"]["kind"] == "categorical" and set(schema["city"]["categories"]) == {"Lyon", "Paris", "Nice"}


def test_split_sizes_and_stratification(cls_df):
    y = cls_df["churned"]
    splits, notes = make_splits(y, "classification", 0.7, 0.15, 0.15, random_state=0)
    sizes = {k: len(v) for k, v in splits.items()}
    assert sum(sizes.values()) == len(y) and abs(sizes["train"] - 210) <= 2
    assert not set(splits["train"]) & set(splits["test"]) and not set(splits["validation"]) & set(splits["test"])
    rate = (y == "yes").mean()
    for part in splits.values():
        assert abs((y.iloc[part] == "yes").mean() - rate) < 0.05
    assert any("Stratified" in n for n in notes)


def test_time_based_split_keeps_order():
    y = pd.Series(np.arange(100.0))
    dates = pd.Series(pd.date_range("2024-01-01", periods=100)[::-1].astype(str))
    splits, _ = make_splits(y, "regression", 0.7, 0.15, 0.15, time_values=dates)
    assert pd.to_datetime(dates.iloc[splits["train"]]).max() < pd.to_datetime(dates.iloc[splits["validation"]]).min()
    assert pd.to_datetime(dates.iloc[splits["validation"]]).max() < pd.to_datetime(dates.iloc[splits["test"]]).min()


def test_cv_strategy(cls_df, reg_df):
    _, desc, folds = make_cv(cls_df["churned"], "classification", 5, 0)
    assert "Stratified" in desc and folds == 5
    _, desc, _ = make_cv(reg_df["rent"], "regression", 4, 0)
    assert desc == "4-fold"


def test_invalid_split_configuration():
    with pytest.raises(ValueError):
        TrainingConfig(target="y", train_size=0.8, validation_size=0.2, test_size=0.2)
    with pytest.raises(ValueError):
        TrainingConfig(target="y", split_strategy="time")
