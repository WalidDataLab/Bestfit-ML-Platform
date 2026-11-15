"""Experiment orchestration: prepare data, split, benchmark, tune, select."""
from __future__ import annotations

import time
import uuid
import warnings
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from . import benchmarking as bench
from .base import ModelSpec, resolve_specs
from .classification import CLASSIFIERS
from .config import CLASSIFICATION_OBJECTIVES, REGRESSION_OBJECTIVES, TrainingConfig
from .evaluation import (classification_curves, cost_analysis, default_metric, evaluate_model,
                         higher_is_better, make_scorer_for, regression_points)
from .model_selection import rank_models
from .preprocessing import adapt_param_names, build_feature_schema, build_pipeline, preprocessing_summary
from .problem_detection import default_positive_class, detect_problem_type
from .regression import REGRESSORS
from .splitting import make_cv, make_splits
from .tuning import tune_pipeline
from .utils import normalise_label, to_jsonable

ProgressFn = Callable[[float, str], None]


def get_registry(problem_type: str) -> dict[str, ModelSpec]:
    return CLASSIFIERS if problem_type == "classification" else REGRESSORS


def prepare_data(df: pd.DataFrame, config: TrainingConfig, suggested_exclusions: Optional[list[dict]] = None) -> dict:
    """Build X / y from the raw frame. Every dropped row or column is reported in ``notes``."""
    notes: list[str] = []
    if config.target not in df.columns:
        raise ValueError(f"Target column '{config.target}' not found in the dataset.")
    problem_type = config.problem_type or detect_problem_type(df[config.target])["problem_type"]

    if config.exclude_columns is None:
        excluded = [s["column"] for s in (suggested_exclusions or []) if s["column"] != config.target]
        if excluded:
            reasons = {s["column"]: s["reason"] for s in suggested_exclusions}
            notes.append("No exclusion list was provided, so the profiler's suggestions were applied: "
                         + ", ".join(f"{c} ({reasons[c]})" for c in excluded) + ".")
    else:
        unknown = [c for c in config.exclude_columns if c not in df.columns]
        if unknown:
            raise ValueError(f"Excluded columns not found in the dataset: {unknown}")
        excluded = [c for c in config.exclude_columns if c != config.target]
    if config.time_column and config.time_column not in df.columns:
        raise ValueError(f"Time column '{config.time_column}' not found in the dataset.")

    work = df
    n_before = len(work)
    work = work[work[config.target].notna()]
    if len(work) < n_before:
        notes.append(f"{n_before - len(work)} rows were removed because the target is missing.")
    if problem_type == "regression":
        numeric_target = pd.to_numeric(work[config.target], errors="coerce")
        numeric_target = numeric_target.where(np.isfinite(numeric_target))
        bad = int(numeric_target.isna().sum())
        if bad:
            notes.append(f"{bad} rows were removed because the regression target is not a finite number.")
        work = work[numeric_target.notna()]
        y = numeric_target[numeric_target.notna()].astype(float)
    else:
        y = work[config.target].map(normalise_label).astype(object)

    if config.max_rows and len(work) > config.max_rows:
        keep = work.sample(n=config.max_rows, random_state=config.random_state).index
        notes.append(f"The dataset was randomly down-sampled from {len(work)} to {config.max_rows} rows (max_rows).")
        work, y = work.loc[keep], y.loc[keep]

    features = [c for c in work.columns if c != config.target and c not in excluded]
    if not features:
        raise ValueError("No feature columns remain after exclusions.")
    X = work[features].reset_index(drop=True)
    time_values = work[config.time_column].reset_index(drop=True) if config.time_column else None
    y = y.reset_index(drop=True)
    y.name = config.target

    classes, positive = None, None
    if problem_type == "classification":
        counts = y.value_counts()
        classes = sorted(str(c) for c in counts.index)
        if len(classes) < 2:
            raise ValueError("The target has fewer than two classes; classification is impossible.")
        if len(classes) == 2:
            positive = config.positive_class or default_positive_class(classes, counts)
            if positive not in classes:
                raise ValueError(f"positive_class '{positive}' is not one of the target classes {classes}.")
        elif config.positive_class:
            notes.append("positive_class is ignored for multiclass targets; macro averages are reported.")
    return {"X": X, "y": y, "problem_type": problem_type, "classes": classes, "positive_class": positive,
            "excluded_columns": excluded, "notes": notes, "time_values": time_values}


def _aggregate_folds(fold_metrics: list[dict]) -> dict:
    out = {}
    for key in fold_metrics[0]:
        values = [m[key] for m in fold_metrics if isinstance(m.get(key), (int, float)) and not isinstance(m.get(key), bool)]
        if values:
            out[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "n_folds": len(values)}
        elif all(m.get(key) is None for m in fold_metrics):
            out[key] = {"mean": None, "std": None, "n_folds": 0}
    return out


def benchmark_model(spec: ModelSpec, ctx: dict, params: dict | None = None, tuned: bool = False,
                    tuning: dict | None = None) -> dict:
    """Cross-validate, fit, evaluate on validation and measure resources for one algorithm.

    Never raises: a failure is returned as a run with ``status='failed'`` and the error message.
    """
    config: TrainingConfig = ctx["config"]
    run_id = uuid.uuid4().hex
    run = {"run_id": run_id, "algorithm": spec.key, "name": spec.name + (" (tuned)" if tuned else ""),
           "family": spec.family, "tuned": tuned, "status": "failed", "error": None, "warnings": [],
           "note": spec.note, "tuning": tuning, "cv": None, "validation": None, "benchmark": {},
           "details": {}, "hyperparameters": None, "artifact": None}
    X_tr, y_tr, X_val, y_val = ctx["X_train"], ctx["y_train"], ctx["X_val"], ctx["y_val"]
    pt, pos, cost = ctx["problem_type"], ctx["positive_class"], ctx["cost"]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline = build_pipeline(X_tr, spec, config, params)
            run["preprocessing"] = preprocessing_summary(X_tr, spec, config)

            # 1) Cross-validation on the training set only (preprocessing refitted per fold).
            fold_metrics, fit_times = [], []
            cv_start = time.perf_counter()
            for tr_idx, te_idx in ctx["cv"].split(X_tr, y_tr):
                fold_pipe = clone(pipeline)
                t0 = time.perf_counter()
                fold_pipe.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
                fit_times.append(time.perf_counter() - t0)
                fold_metrics.append(evaluate_model(fold_pipe, X_tr.iloc[te_idx], y_tr.iloc[te_idx], pt, pos,
                                                   details=False, cost=cost))
            cv_duration = time.perf_counter() - cv_start
            run["cv"] = {"strategy": ctx["cv_description"], "n_folds": len(fit_times),
                         "metrics": _aggregate_folds(fold_metrics)}

            # 2) Final fit on the full training set with resource measurement.
            fit_stats = bench.measure_fit(pipeline, X_tr, y_tr)

            # 3) Validation metrics (hold-out, not used for fitting).
            run["validation"] = evaluate_model(pipeline, X_val, y_val, pt, pos, details=True, cost=cost)
            if pt == "classification":
                run["details"]["curves"] = classification_curves(pipeline, X_val, y_val, pos)
                if cost and cost.get("enabled") and pos:
                    run["details"]["cost_analysis"] = cost_analysis(
                        pipeline, X_val, y_val, pos, cost["false_negative_cost"], cost["false_positive_cost"])
            else:
                run["details"]["points"] = regression_points(y_val, pipeline.predict(X_val), random_state=config.random_state)

            # 4) Prediction latency and serialised size.
            latency = bench.measure_latency(pipeline, X_val)
            sizes = bench.serialized_sizes(pipeline)
            artifact = Path(ctx["workdir"]) / f"{run_id}.joblib"
            joblib.dump(pipeline, artifact)
            tuning_s = (tuning or {}).get("tuning_duration_s", 0.0)
            run["benchmark"] = {
                **fit_stats, "cv_duration_s": round(cv_duration, 5),
                "avg_fit_time_s": round(float(np.mean(fit_times)), 5),
                "tuning_duration_s": tuning_s,
                "total_training_time_s": round(fit_stats["train_time_s"] + cv_duration + tuning_s, 5),
                **latency, **sizes, "disk_size_mb": round(artifact.stat().st_size / bench.MB, 5),
                "n_train_samples": int(len(X_tr)), "n_input_features": int(X_tr.shape[1]),
                "n_features_after_preprocessing": bench.n_output_features(pipeline),
            }
            run["hyperparameters"] = to_jsonable(pipeline.named_steps["model"].get_params())
            run["artifact"] = artifact.name
            run["status"] = "completed"
        run["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught})[:10]
    except Exception as exc:  # reported to the user, never swallowed
        run["status"] = "failed"
        run["error"] = f"{type(exc).__name__}: {str(exc)[:800]}"
    return to_jsonable(run)


def run_experiment(df: pd.DataFrame, config: TrainingConfig, workdir: str | Path,
                   progress: Optional[ProgressFn] = None, suggested_exclusions: Optional[list[dict]] = None,
                   dataset_info: Optional[dict] = None) -> dict:
    """Run a full benchmark. The test split is created but never evaluated here."""
    progress = progress or (lambda fraction, message: None)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    progress(0.02, "Preparing data")

    prep = prepare_data(df, config, suggested_exclusions)
    X, y, pt = prep["X"], prep["y"], prep["problem_type"]
    notes = list(prep["notes"])
    registry = get_registry(pt)
    specs = resolve_specs(registry, config.algorithms)

    allowed = CLASSIFICATION_OBJECTIVES if pt == "classification" else REGRESSION_OBJECTIVES
    metric = config.primary_metric or default_metric(pt)
    if metric not in allowed:
        raise ValueError(f"primary_metric '{metric}' is not valid for {pt}. Choose one of {allowed}.")

    splits, split_notes = make_splits(y, pt, config.train_size, config.validation_size, config.test_size,
                                      config.random_state, prep["time_values"] if config.split_strategy == "time" else None)
    notes += split_notes
    np.savez(workdir / "split.npz", **splits)
    X_train, y_train = X.iloc[splits["train"]], y.iloc[splits["train"]]
    X_val, y_val = X.iloc[splits["validation"]], y.iloc[splits["validation"]]
    time_ordered = config.split_strategy == "time"
    cv, cv_desc, _ = make_cv(y_train, pt, config.cv_folds, config.random_state, time_ordered)
    if pt == "classification" and len(prep["classes"]) > 2 and metric in ("recall", "precision"):
        notes.append(f"For multiclass targets '{metric}' is the macro average over classes.")

    cost = config.cost.model_dump() if (config.cost.enabled and prep["positive_class"]) else None
    if config.cost.enabled and not prep["positive_class"]:
        notes.append("Cost-sensitive evaluation is only available for binary classification and was skipped.")
    ctx = {"config": config, "X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val,
           "problem_type": pt, "positive_class": prep["positive_class"], "cost": cost, "cv": cv,
           "cv_description": cv_desc, "workdir": workdir}

    tune_count = 0
    if config.tuning.enabled:
        tune_count = len(config.tuning.models) if config.tuning.models else min(config.tuning.top_k, len(specs))
    total_steps = len(specs) + tune_count

    def budget_left() -> bool:
        return (time.perf_counter() - started) < config.time_budget_seconds

    def skipped(spec: ModelSpec, tuned: bool = False) -> dict:
        return {"run_id": uuid.uuid4().hex, "algorithm": spec.key, "name": spec.name + (" (tuned)" if tuned else ""),
                "family": spec.family, "tuned": tuned, "status": "skipped", "warnings": [], "benchmark": {},
                "details": {}, "cv": None, "validation": None, "tuning": None, "hyperparameters": None, "artifact": None,
                "error": f"Not trained: the experiment time budget of {config.time_budget_seconds:.0f}s was exhausted."}

    runs: list[dict] = []
    for i, spec in enumerate(specs):
        progress(0.05 + 0.85 * i / total_steps, f"Training {spec.name} ({i + 1}/{len(specs)})")
        runs.append(benchmark_model(spec, ctx) if budget_left() else skipped(spec))

    # Optional hyper-parameter tuning (training data only).
    if config.tuning.enabled:
        hib = higher_is_better(metric)
        done = [r for r in runs if r["status"] == "completed" and r["cv"]["metrics"].get(metric, {}).get("mean") is not None]
        if config.tuning.models:
            unknown = [k for k in config.tuning.models if k not in registry]
            if unknown:
                notes.append(f"Tuning skipped for unknown algorithms: {unknown}.")
            tune_keys = [k for k in config.tuning.models if k in registry]
        else:
            ordered = sorted(done, key=lambda r: r["cv"]["metrics"][metric]["mean"], reverse=hib)
            tune_keys = [r["algorithm"] for r in ordered[: config.tuning.top_k]]
        scorer = make_scorer_for(metric, pt, prep["positive_class"])
        tune_cv, _, _ = make_cv(y_train, pt, config.tuning.cv_folds, config.random_state, time_ordered)
        for j, key in enumerate(tune_keys):
            spec = registry[key]
            progress(0.05 + 0.85 * (len(specs) + j) / total_steps, f"Tuning {spec.name}")
            baseline = next((r for r in runs if r["algorithm"] == key and not r["tuned"]), None)
            if not budget_left():
                runs.append(skipped(spec, tuned=True))
                continue
            if not spec.param_grid:
                notes.append(f"{spec.name} has no hyper-parameters to tune; tuning skipped.")
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    base_pipe = build_pipeline(X_train, spec, config)
                    info = tune_pipeline(base_pipe, adapt_param_names(base_pipe, spec.param_grid), X_train, y_train,
                                         scorer, tune_cv, config.tuning.strategy, config.tuning.n_iter,
                                         config.random_state, config.n_jobs)
                best_params = info.pop("best_params_raw")
                info["cv_folds"] = config.tuning.cv_folds
                tuned_run = benchmark_model(spec, ctx, params=best_params, tuned=True, tuning=info)
                if tuned_run["status"] == "completed" and baseline and baseline["status"] == "completed":
                    b = baseline["cv"]["metrics"][metric]["mean"]
                    t = tuned_run["cv"]["metrics"][metric]["mean"]
                    if b is not None and t is not None:
                        tuned_run["tuning"].update({
                            "metric": metric, "baseline_cv_score": b, "tuned_cv_score": t,
                            "improvement": (t - b) if hib else (b - t),
                            "baseline_total_training_time_s": baseline["benchmark"]["total_training_time_s"],
                            "tuned_total_training_time_s": tuned_run["benchmark"]["total_training_time_s"],
                            "training_time_increase_s": round(tuned_run["benchmark"]["total_training_time_s"]
                                                               - baseline["benchmark"]["total_training_time_s"], 4),
                            "caveat": ("The tuned CV score is slightly optimistic because the parameters were chosen "
                                       "on the same training data; the validation score is the unbiased check."),
                        })
                runs.append(tuned_run)
            except Exception as exc:
                failed = skipped(spec, tuned=True)
                failed.update({"status": "failed", "error": f"Tuning failed - {type(exc).__name__}: {str(exc)[:600]}"})
                runs.append(failed)

    progress(0.93, "Ranking models")
    selection = rank_models(runs, metric, config.selection.model_dump())
    for row in selection["ranking"]:
        next(r for r in runs if r["run_id"] == row["run_id"]).update({"rank": row["rank"], "score": row["score"]})

    resolved = config.model_dump()
    resolved.update({"problem_type": pt, "exclude_columns": prep["excluded_columns"], "primary_metric": metric,
                     "positive_class": prep["positive_class"]})
    result = {
        "problem_type": pt,
        "task": None if pt == "regression" else ("binary" if len(prep["classes"]) == 2 else "multiclass"),
        "target": config.target, "classes": prep["classes"], "positive_class": prep["positive_class"],
        "primary_metric": metric, "features": list(X.columns), "excluded_columns": prep["excluded_columns"],
        "feature_schema": build_feature_schema(X_train),
        "split": {"strategy": config.split_strategy, "n_total": int(len(X)),
                  "n_train": int(len(splits["train"])), "n_validation": int(len(splits["validation"])),
                  "n_test": int(len(splits["test"])), "cv": cv_desc,
                  "test_policy": "The test split is untouched during benchmarking, tuning and selection."},
        "dataset": {**(dataset_info or {}),
                    "dataframe_memory_mb": round(float(df.memory_usage(deep=True).sum()) / bench.MB, 4),
                    "n_rows_used": int(len(X))},
        "environment": bench.environment_info(),
        "notes": notes, "runs": runs, "selection": selection,
        "resolved_config": resolved,
        "duration_s": round(time.perf_counter() - started, 3),
        "summary": {"n_models": len(runs), "n_completed": sum(r["status"] == "completed" for r in runs),
                    "n_failed": sum(r["status"] == "failed" for r in runs),
                    "n_skipped": sum(r["status"] == "skipped" for r in runs)},
    }
    progress(1.0, "Finished")
    return to_jsonable(result)


def finalize_model(df: pd.DataFrame, resolved_config: dict, workdir: str | Path, run: dict,
                   refit_on_train_validation: bool = True, threshold: float | None = None) -> dict:
    """Produce the deployable pipeline for a chosen run and evaluate it once on the test set."""
    config = TrainingConfig(**resolved_config)
    prep = prepare_data(df, config)
    X, y, pt, pos = prep["X"], prep["y"], prep["problem_type"], prep["positive_class"]
    splits = np.load(Path(workdir) / "split.npz")
    if max(int(splits[k].max()) for k in ("train", "validation", "test")) >= len(X):
        raise ValueError("The dataset no longer matches the split stored for this experiment.")
    pipeline = joblib.load(Path(workdir) / run["artifact"])  # internal artifact written by this platform
    fit_idx = splits["train"]
    if refit_on_train_validation:
        fit_idx = np.concatenate([splits["train"], splits["validation"]])
        pipeline = clone(pipeline)
        pipeline.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    X_test, y_test = X.iloc[splits["test"]], y.iloc[splits["test"]]
    cost = config.cost.model_dump() if (config.cost.enabled and pos) else None
    test = evaluate_model(pipeline, X_test, y_test, pt, pos, details=True, cost=cost, threshold=threshold)
    details = ({"curves": classification_curves(pipeline, X_test, y_test, pos)} if pt == "classification"
               else {"points": regression_points(y_test, pipeline.predict(X_test))})
    return {
        "pipeline": pipeline, "test_results": to_jsonable(test), "test_details": to_jsonable(details),
        "feature_schema": build_feature_schema(X.iloc[fit_idx]), "sizes": bench.serialized_sizes(pipeline),
        "n_fit_samples": int(len(fit_idx)), "n_test_samples": int(len(X_test)),
        "fitted_on": "train + validation" if refit_on_train_validation else "train",
        "probabilities_available": bool(pt == "classification" and hasattr(pipeline, "predict_proba")),
    }


def load_split_frames(df: pd.DataFrame, resolved_config: dict, workdir: str | Path) -> dict:
    """Rebuild the train / validation frames of an experiment (used by explainability)."""
    config = TrainingConfig(**resolved_config)
    prep = prepare_data(df, config)
    splits = np.load(Path(workdir) / "split.npz")
    X, y = prep["X"], prep["y"]
    return {"X_train": X.iloc[splits["train"]], "y_train": y.iloc[splits["train"]],
            "X_val": X.iloc[splits["validation"]], "y_val": y.iloc[splits["validation"]],
            "problem_type": prep["problem_type"], "positive_class": prep["positive_class"]}
