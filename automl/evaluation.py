"""Metric computation for classification and regression."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

from .utils import round_or_none, to_jsonable

# Direction and meaning of every reported metric.
METRIC_INFO = {
    "accuracy": ("Accuracy", True, "Share of correct predictions. Misleading when classes are imbalanced."),
    "balanced_accuracy": ("Balanced Accuracy", True, "Mean recall over classes; robust to imbalance."),
    "precision": ("Precision", True, "Of the predicted positives, the share that is truly positive."),
    "recall": ("Recall", True, "Of the true positives, the share that was found (sensitivity)."),
    "f1": ("F1", True, "Harmonic mean of precision and recall."),
    "specificity": ("Specificity", True, "Of the true negatives, the share correctly rejected."),
    "precision_macro": ("Precision (macro)", True, "Unweighted mean of per-class precision."),
    "recall_macro": ("Recall (macro)", True, "Unweighted mean of per-class recall."),
    "f1_macro": ("F1 (macro)", True, "Unweighted mean of per-class F1; every class counts equally."),
    "precision_weighted": ("Precision (weighted)", True, "Per-class precision weighted by class frequency."),
    "recall_weighted": ("Recall (weighted)", True, "Per-class recall weighted by class frequency."),
    "f1_weighted": ("F1 (weighted)", True, "Per-class F1 weighted by class frequency."),
    "f1_micro": ("F1 (micro)", True, "F1 over all decisions pooled; equals accuracy for single-label tasks."),
    "roc_auc": ("ROC-AUC", True, "Probability that a random positive is ranked above a random negative."),
    "pr_auc": ("PR-AUC (Average Precision)", True, "Area under the precision-recall curve; informative for rare positives."),
    "brier_score": ("Brier score", False, "Mean squared error of predicted probabilities (calibration + sharpness)."),
    "log_loss": ("Log loss", False, "Penalises confident wrong probabilities."),
    "expected_cost": ("Average misclassification cost", False, "Mean configured cost of false negatives and false positives."),
    "mae": ("MAE", False, "Mean absolute error, in target units."),
    "mse": ("MSE", False, "Mean squared error, in squared target units."),
    "rmse": ("RMSE", False, "Root mean squared error, in target units; penalises large errors."),
    "r2": ("R²", True, "Share of target variance explained (1 is perfect, 0 equals predicting the mean)."),
    "median_ae": ("Median Absolute Error", False, "Median absolute error; robust to outliers."),
    "explained_variance": ("Explained Variance", True, "Like R² but ignores a constant bias."),
}


def metric_catalogue() -> dict:
    return {k: {"label": v[0], "higher_is_better": v[1], "description": v[2],
                "direction": "higher is better" if v[1] else "lower is better"} for k, v in METRIC_INFO.items()}


def higher_is_better(metric: str) -> bool:
    return METRIC_INFO[metric][1]


def default_metric(problem_type: str) -> str:
    return "f1_macro" if problem_type == "classification" else "rmse"


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def classifier_scores(pipeline, X) -> dict:
    """Return class scores from a fitted classifier pipeline.

    ``proba`` is an (n, k) array or None. ``decision`` is the raw decision
    function when probabilities are unavailable (e.g. SVM without calibration).
    """
    classes = [str(c) for c in pipeline.classes_]
    proba = decision = None
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = np.asarray(pipeline.predict_proba(X))
        except Exception:  # e.g. SVC(probability=False) exposes the attribute lazily
            proba = None
    if proba is None and hasattr(pipeline, "decision_function"):
        try:
            decision = np.asarray(pipeline.decision_function(X))
        except Exception:
            decision = None
    return {"classes": classes, "proba": proba, "decision": decision}


def _safe(fn, *args, **kwargs):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return round_or_none(fn(*args, **kwargs))
    except Exception:
        return None


def classification_metrics(y_true, y_pred, scores: dict, positive_class: str | None = None,
                           details: bool = True, cost: dict | None = None) -> dict:
    """Compute all classification metrics.

    For binary tasks ``precision`` / ``recall`` / ``f1`` refer to ``positive_class``.
    For multiclass tasks they are macro averages.
    """
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    classes = scores["classes"]
    binary = len(classes) == 2
    proba, decision = scores.get("proba"), scores.get("decision")
    out: dict = {"accuracy": _safe(skm.accuracy_score, y_true, y_pred),
                 "balanced_accuracy": _safe(skm.balanced_accuracy_score, y_true, y_pred)}
    for avg in ("macro", "weighted"):
        out[f"precision_{avg}"] = _safe(skm.precision_score, y_true, y_pred, average=avg, labels=classes, zero_division=0)
        out[f"recall_{avg}"] = _safe(skm.recall_score, y_true, y_pred, average=avg, labels=classes, zero_division=0)
        out[f"f1_{avg}"] = _safe(skm.f1_score, y_true, y_pred, average=avg, labels=classes, zero_division=0)
    out["f1_micro"] = _safe(skm.f1_score, y_true, y_pred, average="micro", labels=classes, zero_division=0)

    cm = skm.confusion_matrix(y_true, y_pred, labels=classes)
    if binary:
        pos = positive_class if positive_class in classes else classes[1]
        pos_idx = classes.index(pos)
        neg_idx = 1 - pos_idx
        tp, fn = int(cm[pos_idx, pos_idx]), int(cm[pos_idx, neg_idx])
        fp, tn = int(cm[neg_idx, pos_idx]), int(cm[neg_idx, neg_idx])
        out["precision"] = _safe(skm.precision_score, y_true, y_pred, pos_label=pos, zero_division=0)
        out["recall"] = _safe(skm.recall_score, y_true, y_pred, pos_label=pos, zero_division=0)
        out["f1"] = _safe(skm.f1_score, y_true, y_pred, pos_label=pos, zero_division=0)
        out["specificity"] = round_or_none(tn / (tn + fp)) if (tn + fp) else None
        score_pos = proba[:, pos_idx] if proba is not None else (
            (decision if pos_idx == 1 else -decision) if decision is not None else None)
        y_bin = (y_true == pos).astype(int)
        if score_pos is not None and len(np.unique(y_bin)) == 2:
            out["roc_auc"] = _safe(skm.roc_auc_score, y_bin, score_pos)
            out["pr_auc"] = _safe(skm.average_precision_score, y_bin, score_pos)
        else:
            out["roc_auc"] = out["pr_auc"] = None
        if proba is not None:
            out["brier_score"] = _safe(skm.brier_score_loss, y_bin, proba[:, pos_idx])
            out["log_loss"] = _safe(skm.log_loss, y_true, proba, labels=classes)
        if cost and cost.get("enabled"):
            total = fn * cost["false_negative_cost"] + fp * cost["false_positive_cost"]
            out["expected_cost"] = round_or_none(total / max(len(y_true), 1))
        if details:
            out["positive_class"] = pos
            out["counts"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    else:
        out["precision"], out["recall"], out["f1"] = out["precision_macro"], out["recall_macro"], out["f1_macro"]
        spec = []
        total = cm.sum()
        for i in range(len(classes)):
            fp_i = cm[:, i].sum() - cm[i, i]
            tn_i = total - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
            if tn_i + fp_i:
                spec.append(tn_i / (tn_i + fp_i))
        out["specificity"] = round_or_none(np.mean(spec)) if spec else None
        out["roc_auc"] = out["pr_auc"] = None
        if proba is not None and len(np.unique(y_true)) == len(classes):
            out["roc_auc"] = _safe(skm.roc_auc_score, y_true, proba, multi_class="ovr", average="macro", labels=classes)
            y_onehot = label_binarize(y_true, classes=classes)
            out["pr_auc"] = _safe(skm.average_precision_score, y_onehot, proba, average="macro")
            out["log_loss"] = _safe(skm.log_loss, y_true, proba, labels=classes)
    if details:
        out["confusion_matrix"] = {"labels": classes, "matrix": cm.tolist()}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["classification_report"] = to_jsonable(skm.classification_report(
                y_true, y_pred, labels=classes, output_dict=True, zero_division=0))
        out["averaging"] = ("precision/recall/f1 refer to the positive class" if binary
                            else "precision/recall/f1/specificity/roc_auc/pr_auc are macro averages (one-vs-rest)")
    return out


def predict_with_threshold(scores: dict, positive_class: str, threshold: float) -> np.ndarray:
    """Binary decision using a custom probability threshold for the positive class."""
    classes = scores["classes"]
    pos_idx = classes.index(positive_class)
    neg = classes[1 - pos_idx]
    return np.where(scores["proba"][:, pos_idx] >= threshold, positive_class, neg)


def evaluate_classifier(pipeline, X, y, positive_class=None, details=True, cost=None, threshold=None) -> dict:
    scores = classifier_scores(pipeline, X)
    binary = len(scores["classes"]) == 2
    if threshold is not None and binary and scores["proba"] is not None and positive_class in scores["classes"]:
        y_pred = predict_with_threshold(scores, positive_class, threshold)
    else:
        y_pred = np.asarray(pipeline.predict(X)).astype(str)
    result = classification_metrics(y, y_pred, scores, positive_class, details, cost)
    result["probabilities_available"] = scores["proba"] is not None
    return result


def _thin(*arrays, max_points: int = 200):
    n = len(arrays[0])
    if n <= max_points:
        return [np.asarray(a) for a in arrays]
    keep = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return [np.asarray(a)[keep] for a in arrays]


def classification_curves(pipeline, X, y, positive_class=None, max_classes: int = 10) -> dict:
    """ROC and precision-recall curve points (one-vs-rest per class for multiclass)."""
    scores = classifier_scores(pipeline, X)
    classes = scores["classes"]
    y = np.asarray(y).astype(str)
    proba, decision = scores["proba"], scores["decision"]
    curves = {"roc": [], "pr": [], "calibration": None, "score_type": None}
    if proba is None and decision is None:
        return curves
    curves["score_type"] = "probability" if proba is not None else "decision_function"
    if len(classes) == 2:
        pos = positive_class if positive_class in classes else classes[1]
        idx = classes.index(pos)
        s = proba[:, idx] if proba is not None else (decision if idx == 1 else -decision)
        targets = [(pos, s)]
    else:
        if proba is None:
            return curves
        targets = [(c, proba[:, i]) for i, c in enumerate(classes[:max_classes])]
    for label, s in targets:
        y_bin = (y == label).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = skm.roc_curve(y_bin, s)
        fpr, tpr = _thin(fpr, tpr)
        curves["roc"].append({"class": label, "fpr": to_jsonable(np.round(fpr, 5)), "tpr": to_jsonable(np.round(tpr, 5)),
                              "auc": round_or_none(skm.roc_auc_score(y_bin, s))})
        prec, rec, _ = skm.precision_recall_curve(y_bin, s)
        prec, rec = _thin(prec, rec)
        curves["pr"].append({"class": label, "precision": to_jsonable(np.round(prec, 5)),
                             "recall": to_jsonable(np.round(rec, 5)),
                             "average_precision": round_or_none(skm.average_precision_score(y_bin, s)),
                             "baseline": round_or_none(y_bin.mean())})
    if len(classes) == 2 and proba is not None and curves["roc"]:
        from sklearn.calibration import calibration_curve
        y_bin = (y == targets[0][0]).astype(int)
        frac, mean_pred = calibration_curve(y_bin, targets[0][1], n_bins=10, strategy="quantile")
        curves["calibration"] = {"mean_predicted": to_jsonable(np.round(mean_pred, 5)),
                                 "fraction_positive": to_jsonable(np.round(frac, 5))}
    return curves


def cost_analysis(pipeline, X, y, positive_class: str, fn_cost: float, fp_cost: float) -> dict | None:
    """Total cost at the default decision and the cost-minimising threshold (binary, needs probabilities)."""
    scores = classifier_scores(pipeline, X)
    classes = scores["classes"]
    if len(classes) != 2 or positive_class not in classes:
        return None
    y_bin = (np.asarray(y).astype(str) == positive_class).astype(int)
    default_pred = (np.asarray(pipeline.predict(X)).astype(str) == positive_class).astype(int)

    def _cost(pred):
        fn = int(((y_bin == 1) & (pred == 0)).sum())
        fp = int(((y_bin == 0) & (pred == 1)).sum())
        return fn, fp, fn * fn_cost + fp * fp_cost

    fn, fp, total = _cost(default_pred)
    result = {"false_negative_cost": fn_cost, "false_positive_cost": fp_cost, "n_samples": int(len(y_bin)),
              "default_decision": {"false_negatives": fn, "false_positives": fp, "total_cost": total,
                                   "average_cost": total / max(len(y_bin), 1)},
              "predict_all_negative_cost": float(y_bin.sum() * fn_cost),
              "predict_all_positive_cost": float((1 - y_bin).sum() * fp_cost),
              "threshold_curve": None, "optimal_threshold": None}
    if scores["proba"] is not None:
        p = scores["proba"][:, classes.index(positive_class)]
        thresholds = np.round(np.linspace(0.02, 0.98, 49), 2)
        rows = []
        for t in thresholds:
            fn_t, fp_t, c_t = _cost((p >= t).astype(int))
            rows.append({"threshold": float(t), "false_negatives": fn_t, "false_positives": fp_t, "total_cost": c_t})
        best = min(rows, key=lambda r: (r["total_cost"], abs(r["threshold"] - 0.5)))
        result["threshold_curve"] = rows
        result["optimal_threshold"] = best
        result["note"] = ("The cost-minimising threshold is estimated on the validation set. It is only as "
                          "trustworthy as the probabilities are calibrated and the costs are realistic.")
    return to_jsonable(result)


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = skm.mean_squared_error(y_true, y_pred)
    return {
        "mae": round_or_none(skm.mean_absolute_error(y_true, y_pred)),
        "mse": round_or_none(mse),
        "rmse": round_or_none(np.sqrt(mse)),
        "r2": _safe(skm.r2_score, y_true, y_pred),
        "median_ae": round_or_none(skm.median_absolute_error(y_true, y_pred)),
        "explained_variance": _safe(skm.explained_variance_score, y_true, y_pred),
    }


def regression_points(y_true, y_pred, max_points: int = 1000, random_state: int = 0) -> dict:
    """Sample of actual vs predicted values for the scatter and residual plots."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) > max_points:
        keep = np.random.default_rng(random_state).choice(len(y_true), max_points, replace=False)
        y_true, y_pred = y_true[keep], y_pred[keep]
    return {"actual": to_jsonable(y_true), "predicted": to_jsonable(y_pred),
            "residual": to_jsonable(y_true - y_pred)}


def evaluate_model(pipeline, X, y, problem_type: str, positive_class=None, details=True, cost=None, threshold=None) -> dict:
    if problem_type == "classification":
        return evaluate_classifier(pipeline, X, y, positive_class, details, cost, threshold)
    return regression_metrics(y, pipeline.predict(X))


def make_scorer_for(metric: str, problem_type: str, positive_class=None):
    """Scorer callable ``(estimator, X, y) -> float`` where larger is always better.

    Used by hyper-parameter search and permutation importance so that they
    optimise exactly the metric shown in the benchmark.
    """
    sign = 1.0 if higher_is_better(metric) else -1.0

    def scorer(estimator, X, y):
        value = evaluate_model(estimator, X, y, problem_type, positive_class, details=False).get(metric)
        return float("nan") if value is None else sign * value

    return scorer
