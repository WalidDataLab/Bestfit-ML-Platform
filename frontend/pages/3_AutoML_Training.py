import time

import streamlit as st

from components import api, ui

ui.page("AutoML Training", "Configure and launch a benchmark experiment")
dataset = ui.select_dataset()
if not dataset.get("selected_target"):
    st.info("Select a target column in **Dataset Manager** first.")
    st.stop()
profile = ui.call(api.get, f"/api/datasets/{dataset['id']}/profile")
reference = ui.call(api.get_static, "/api/algorithms")
analysis = profile["target_analysis"]
problem = dataset["problem_type"]
columns = [c["name"] for c in profile["columns"]]

st.markdown(f"**Target:** `{dataset['selected_target']}` · **Task:** {problem} · **Excluded columns:** "
            f"{dataset['excluded_columns'] if dataset['excluded_columns'] is not None else 'profiler suggestions (not confirmed)'}")

# ----------------------------- algorithms --------------------------------- #
st.subheader("Algorithms")
specs = reference[problem]
names = {s["key"]: s["name"] for s in specs}
algorithms = st.multiselect("Enabled algorithms", list(names), default=list(names), format_func=names.get)
slow = [s for s in specs if s["key"] in algorithms and s["note"]]
if slow and profile["n_rows"] > 20000:
    st.warning("On this dataset size these may be slow: " + "; ".join(f"{s['name']} - {s['note']}" for s in slow))

# ----------------------------- validation --------------------------------- #
st.subheader("Split and validation")
c1, c2, c3, c4 = st.columns(4)
train_pct = c1.slider("Training %", 50, 90, 70, 5)
val_pct = c2.slider("Validation %", 5, 30, 15, 5)
test_pct = 100 - train_pct - val_pct
c3.metric("Test %", test_pct)
cv_folds = c4.number_input("Cross-validation folds", 2, 10, 5)
if test_pct < 5:
    st.error("Training + validation must leave at least 5% for the test set.")
    st.stop()
c1, c2, c3 = st.columns(3)
random_state = c1.number_input("Random state", 0, 10_000, 42)
date_columns = profile["datetime_columns"]
split_strategy = c2.selectbox("Split strategy", ["random", "time"],
                              format_func={"random": "Random (stratified for classification)", "time": "Time-based"}.get)
time_column = c3.selectbox("Time column", columns, index=columns.index(date_columns[0]) if date_columns else 0) \
    if split_strategy == "time" else None
if date_columns and split_strategy == "random":
    st.warning(f"Date columns detected ({date_columns}). If rows are time-ordered, a random split lets the model "
               "learn from the future (temporal leakage). Consider the time-based split.")

# ----------------------------- objective ---------------------------------- #
st.subheader("Optimisation objective")
metrics = reference["metrics"]
objectives = reference["objectives"][problem]
c1, c2, c3 = st.columns(3)
metric = c1.selectbox("Primary metric", objectives,
                      format_func=lambda k: f"{metrics[k]['label']} ({metrics[k]['direction']})")
c1.caption(metrics[metric]["description"])
basis = c2.selectbox("Ranking basis", ["cv", "validation"],
                     format_func={"cv": "Cross-validation mean", "validation": "Validation split"}.get)
positive_class = None
binary = problem == "classification" and analysis.get("n_classes") == 2
if binary:
    classes = [d["class"] for d in analysis["distribution"]]
    suggested = analysis.get("suggested_positive_class")
    positive_class = c3.selectbox("Positive class", classes, index=classes.index(suggested) if suggested in classes else 0,
                                  help="Precision, recall, F1, ROC-AUC and PR-AUC are reported for this class.")

with st.expander("Multi-criteria priorities (optional)"):
    st.caption("Weights are normalised to sum to 1. Default: predictive performance only. The preset is the "
               "example from the specification, not a universal default.")
    preset = st.checkbox("Use example preset (60 / 10 / 15 / 10 / 5)")
    ex = reference["example_weights"]
    w = st.columns(5)
    weights = {
        "performance": w[0].slider("Performance", 0.0, 1.0, ex["performance"] if preset else 1.0, 0.05),
        "training_speed": w[1].slider("Training speed", 0.0, 1.0, ex["training_speed"] if preset else 0.0, 0.05),
        "inference_speed": w[2].slider("Inference speed", 0.0, 1.0, ex["inference_speed"] if preset else 0.0, 0.05),
        "memory": w[3].slider("Memory", 0.0, 1.0, ex["memory"] if preset else 0.0, 0.05),
        "model_size": w[4].slider("Model size", 0.0, 1.0, ex["model_size"] if preset else 0.0, 0.05),
    }
    use_gate = st.checkbox("Minimum quality requirement on the primary metric")
    min_score = st.number_input("Threshold (models worse than this are filtered out)", value=0.5, format="%.4f") if use_gate else None

# ----------------------------- tuning ------------------------------------- #
with st.expander("Hyper-parameter tuning (optional, slower)"):
    tune = st.checkbox("Enable tuning")
    t = st.columns(4)
    strategy = t[0].selectbox("Search strategy", ["random", "grid"],
                              format_func={"random": "RandomizedSearchCV", "grid": "GridSearchCV"}.get)
    n_iter = t[1].number_input("Iterations (random search)", 1, 100, 10)
    tune_folds = t[2].number_input("Tuning CV folds", 2, 10, 3)
    top_k = t[3].number_input("Tune the top-k baseline models", 1, 5, 1)
    tunable = [s["key"] for s in specs if s["tunable"] and s["key"] in algorithms]
    tune_models = st.multiselect("…or tune these algorithms explicitly", tunable, format_func=names.get)
    st.caption("Tuning optimises the primary metric with cross-validation on the training split only.")

with st.expander("Preprocessing, cost-sensitive evaluation and limits"):
    p = st.columns(4)
    num_imp = p[0].selectbox("Numeric imputation", ["median", "mean"])
    cat_imp = p[1].selectbox("Categorical imputation", ["most_frequent", "constant"])
    max_cat = p[2].number_input("Max one-hot columns per feature", 2, 500, 50)
    svm_proba = p[3].checkbox("SVM probabilities (Platt calibration)", value=False) if problem == "classification" else False
    cost_cfg = {"enabled": False}
    if binary:
        k = st.columns(3)
        cost_on = k[0].checkbox("Cost-sensitive evaluation")
        fn_cost = k[1].number_input("Cost of a false negative", 0.0, 1e6, 5.0)
        fp_cost = k[2].number_input("Cost of a false positive", 0.0, 1e6, 1.0)
        cost_cfg = {"enabled": cost_on, "false_negative_cost": fn_cost, "false_positive_cost": fp_cost}
    lim = st.columns(3)
    budget = lim[0].number_input("Time budget (seconds)", 10, 86_400, 900)
    max_rows = lim[1].number_input("Max rows used (0 = server limit)", 0, 10_000_000, 0)
    unit = lim[2].text_input("Output unit (regression, optional)") if problem == "regression" else ""

if st.button("Start training", type="primary", disabled=not algorithms):
    payload = {
        "algorithms": algorithms, "train_size": train_pct / 100, "validation_size": val_pct / 100,
        "test_size": test_pct / 100, "cv_folds": int(cv_folds), "random_state": int(random_state),
        "split_strategy": split_strategy, "time_column": time_column, "primary_metric": metric,
        "positive_class": positive_class, "numeric_imputation": num_imp, "categorical_imputation": cat_imp,
        "max_categories": int(max_cat), "svm_probability": bool(svm_proba), "time_budget_seconds": float(budget),
        "max_rows": int(max_rows) or None, "output_unit": unit or None, "cost": cost_cfg,
        "tuning": {"enabled": tune, "strategy": strategy, "n_iter": int(n_iter), "cv_folds": int(tune_folds),
                   "top_k": int(top_k), "models": tune_models or None},
        "selection": {"basis": basis, "weights": weights, "min_primary_score": min_score},
    }
    experiment, error = ui.try_call(api.post, f"/api/datasets/{dataset['id']}/train", json=payload)
    if error:
        st.error(error)
    else:
        st.session_state["experiment_id"] = experiment["id"]
        st.session_state["watch_experiment"] = experiment["id"]

watch = st.session_state.get("watch_experiment")
if watch:
    st.subheader("Training progress")
    bar, status_box = st.progress(0.0), st.empty()
    while True:
        experiment, error = ui.try_call(api.get, f"/api/experiments/{watch}")
        if error:
            st.error(error)
            break
        bar.progress(min(max(experiment["progress"] or 0.0, 0.0), 1.0))
        status_box.write(f"**{experiment['status']}** - {experiment['message'] or ''}")
        if experiment["status"] in ("completed", "failed"):
            break
        time.sleep(1.0)
    if experiment and experiment["status"] == "completed":
        st.success(f"Experiment finished: {experiment['message']}. Open **Model Benchmark** to compare the models.")
        st.session_state.pop("watch_experiment", None)
    elif experiment and experiment["status"] == "failed":
        st.error(f"Experiment failed: {experiment['error']}")
        st.session_state.pop("watch_experiment", None)

ui.footer()
