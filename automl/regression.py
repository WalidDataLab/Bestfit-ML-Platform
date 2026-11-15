"""Benchmark registry for regression algorithms."""
from __future__ import annotations

from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .base import ModelSpec

REGRESSORS: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "linear_regression", "Linear Regression", family="linear", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: LinearRegression()),
    ModelSpec(
        "ridge", "Ridge Regression", family="linear", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: Ridge(alpha=1.0, random_state=random_state),
        param_grid={"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    ModelSpec(
        "lasso", "Lasso Regression", family="linear", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: Lasso(alpha=0.01, max_iter=10000, random_state=random_state),
        param_grid={"model__alpha": [0.001, 0.01, 0.1, 1.0]}),
    ModelSpec(
        "decision_tree", "Decision Tree Regressor", family="tree",
        factory=lambda random_state, n_jobs, **o: DecisionTreeRegressor(random_state=random_state),
        param_grid={"model__max_depth": [3, 5, 10, None], "model__min_samples_leaf": [1, 5, 20]}),
    ModelSpec(
        "random_forest", "Random Forest Regressor", family="ensemble",
        factory=lambda random_state, n_jobs, **o: RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs),
        param_grid={"model__n_estimators": [100, 200, 400], "model__max_depth": [None, 10, 20],
                    "model__min_samples_leaf": [1, 5]}),
    ModelSpec(
        "extra_trees", "Extra Trees Regressor", family="ensemble",
        factory=lambda random_state, n_jobs, **o: ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs),
        param_grid={"model__n_estimators": [100, 200, 400], "model__max_depth": [None, 10, 20],
                    "model__min_samples_leaf": [1, 5]}),
    ModelSpec(
        "svr", "Support Vector Regressor", family="kernel", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: SVR(kernel="rbf", C=1.0, gamma="scale"),
        param_grid={"model__C": [0.1, 1.0, 10.0, 100.0], "model__epsilon": [0.01, 0.1, 1.0]},
        note="Sensitive to the scale of the target; training cost grows roughly quadratically with rows."),
    ModelSpec(
        "adaboost", "AdaBoost Regressor", family="ensemble",
        factory=lambda random_state, n_jobs, **o: AdaBoostRegressor(n_estimators=100, random_state=random_state),
        param_grid={"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.1, 0.5, 1.0]}),
    ModelSpec(
        "gradient_boosting", "Gradient Boosting Regressor", family="ensemble",
        factory=lambda random_state, n_jobs, **o: GradientBoostingRegressor(random_state=random_state),
        param_grid={"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
                    "model__max_depth": [2, 3, 4]}),
    ModelSpec(
        "hist_gradient_boosting", "HistGradientBoosting Regressor", family="ensemble", requires_dense=True,
        factory=lambda random_state, n_jobs, **o: HistGradientBoostingRegressor(random_state=random_state),
        param_grid={"model__learning_rate": [0.03, 0.1, 0.2], "model__max_iter": [100, 200],
                    "model__max_leaf_nodes": [15, 31, 63]}),
]}
