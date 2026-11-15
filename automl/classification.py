"""Benchmark registry for classification algorithms."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .base import ModelSpec

def _build_svc(random_state: int, with_probability: bool):
    """RBF SVM. Probabilities are only produced when explicitly enabled, in which case the
    decision scores are calibrated with Platt scaling fitted on internal cross-validation folds."""
    svc = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state)
    if with_probability:
        return CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
    return svc


CLASSIFIERS: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "logistic_regression", "Logistic Regression", family="linear", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: LogisticRegression(max_iter=1000, random_state=random_state),
        param_grid={"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]}),
    ModelSpec(
        "knn", "K-Nearest Neighbors", family="neighbors", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: KNeighborsClassifier(n_neighbors=5, n_jobs=n_jobs),
        param_grid={"model__n_neighbors": [3, 5, 11, 21], "model__weights": ["uniform", "distance"]},
        note="Stores the training set: model size and latency grow with the data."),
    ModelSpec(
        "decision_tree", "Decision Tree", family="tree",
        factory=lambda random_state, n_jobs, **o: DecisionTreeClassifier(random_state=random_state),
        param_grid={"model__max_depth": [3, 5, 10, None], "model__min_samples_leaf": [1, 5, 20]}),
    ModelSpec(
        "random_forest", "Random Forest", family="ensemble",
        factory=lambda random_state, n_jobs, **o: RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs),
        param_grid={"model__n_estimators": [100, 200, 400], "model__max_depth": [None, 10, 20],
                    "model__min_samples_leaf": [1, 5], "model__class_weight": [None, "balanced"]}),
    ModelSpec(
        "extra_trees", "Extra Trees", family="ensemble",
        factory=lambda random_state, n_jobs, **o: ExtraTreesClassifier(
            n_estimators=200, random_state=random_state, n_jobs=n_jobs),
        param_grid={"model__n_estimators": [100, 200, 400], "model__max_depth": [None, 10, 20],
                    "model__min_samples_leaf": [1, 5]}),
    ModelSpec(
        "svm", "Support Vector Machine", family="kernel", needs_scaling=True,
        factory=lambda random_state, n_jobs, **o: _build_svc(random_state, bool(o.get("svm_probability", False))),
        param_grid={"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", 0.01, 0.1]},
        note="Training cost grows roughly quadratically with the number of rows."),
    ModelSpec(
        "adaboost", "AdaBoost", family="ensemble",
        factory=lambda random_state, n_jobs, **o: AdaBoostClassifier(n_estimators=100, random_state=random_state),
        param_grid={"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.1, 0.5, 1.0]}),
    ModelSpec(
        "gradient_boosting", "Gradient Boosting", family="ensemble",
        factory=lambda random_state, n_jobs, **o: GradientBoostingClassifier(random_state=random_state),
        param_grid={"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
                    "model__max_depth": [2, 3, 4]}),
    ModelSpec(
        "hist_gradient_boosting", "HistGradientBoosting", family="ensemble", requires_dense=True,
        factory=lambda random_state, n_jobs, **o: HistGradientBoostingClassifier(random_state=random_state),
        param_grid={"model__learning_rate": [0.03, 0.1, 0.2], "model__max_iter": [100, 200],
                    "model__max_leaf_nodes": [15, 31, 63]}),
]}
