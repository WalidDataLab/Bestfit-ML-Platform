import pandas as pd
import streamlit as st

from components import api, charts, ui

ui.page("Model Benchmark", "Compare predictive quality and computational cost, then register a model")
dataset = ui.select_dataset()
experiment = ui.select_experiment(dataset["id"])
results = ui.call(api.get_results, experiment["id"])
reference = ui.call(api.get_static, "/api/algorithms")
metrics_info = reference["metrics"]

problem, metric = results["problem_type"], results["primary_metric"]
selection = results["selection"]
selected_id = selection["selected_run_id"]
runs = results["runs"]
done = [r for r in runs if r["status"] == "completed"]
not_done = [r for r in runs if r["status"] != "completed"]
selected = next((r for r in done if r["run_id"] == selected_id), None)
split = results["split"]

c = st.columns([1, 1, 0.8, 1.4, 0.8])
task_label = (results.get("task") or problem).capitalize()  # Binary / Multiclass / Regression
c[0].metric("Task", task_label, help=problem)
c[1].metric("Primary metric", metrics_info[metric]["label"].split(" (")[0],
            help=f"{metrics_info[metric]['label']} - {metrics_info[metric]['direction']}")
c[2].metric("Models trained", f"{len(done)} / {len(runs)}")
c[3].metric("Rows: train / val / test", f"{split['n_train']:,} / {split['n_validation']:,} / {split['n_test']:,}")
c[4].metric("Duration", f"{results['duration_s']:.1f} s")
st.caption(f"Target `{results['target']}`" + (f" · positive class `{results['positive_class']}`" if results.get("positive_class") else "")
           + f" · CV: {split['cv']} · {split['test_policy']}")
if results["notes"]:
    with st.expander(f"Data notes ({len(results['notes'])})"):
        ui.bullet_list(results["notes"])

if selected:
    st.markdown(f"<div class='selected-box'><b>Selected model: {selected['name']}</b><br>"
                f"{selection['explanation']['summary']}</div>", unsafe_allow_html=True)
elif not done:
    st.error("No model was trained successfully. See the failures below.")

# ----------------------------- comparison table ---------------------------- #
QUALITY = (["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"] if problem == "classification"
           else ["mae", "rmse", "r2", "median_ae", "explained_variance"])
rows = []
for r in done:
    b, cv = r["benchmark"], r["cv"]["metrics"].get(metric, {})
    row = {"Selected": "★" if r["run_id"] == selected_id else "", "Rank": r.get("rank"), "Model": r["name"],
           f"CV {metrics_info[metric]['label']}": cv.get("mean"), "CV std": cv.get("std")}
    row.update({metrics_info[k]["label"]: r["validation"].get(k) for k in QUALITY})
    row.update({"Train time (s)": b["train_time_s"], "CV time (s)": b["cv_duration_s"],
                "Latency median (ms)": b["single_latency_median_ms"], "Latency mean (ms)": b["single_latency_mean_ms"],
                "Predictions / s": b["predictions_per_second"], "RAM increase (MB)": b["memory_increase_mb"],
                "RAM peak (MB)": b["memory_peak_mb"], "Model size (MB)": b["model_size_mb"]})
    rows.append(row)
table = pd.DataFrame(rows)

st.subheader("Model comparison table")
if not table.empty:
    chosen = st.multiselect("Models shown", table["Model"].tolist(), default=table["Model"].tolist())
    view = table[table["Model"].isin(chosen)].sort_values("Rank", na_position="last")

    def highlight(row):
        return ["background-color: rgba(31,119,180,0.15); font-weight: 600" if row["Selected"] else ""] * len(row)

    numeric_cols = [c for c in view.columns if c not in ("Selected", "Rank", "Model")]
    st.dataframe(view.style.apply(highlight, axis=1).format({c: "{:.4f}" for c in numeric_cols}, na_rep="n/a"),
                 hide_index=True, width="stretch")
    st.caption("Click a column header to sort. Quality columns are measured on the validation split"
               + (" (precision / recall / F1 for the positive class)." if results.get("task") == "binary" else ".")
               + " Latency = one record; RAM = process RSS increase during fitting; size = serialised pipeline.")
    with st.expander("Metric directions and definitions"):
        st.dataframe(pd.DataFrame([{"Metric": metrics_info[k]["label"], "Direction": metrics_info[k]["direction"],
                                    "Meaning": metrics_info[k]["description"]} for k in [metric] + [q for q in QUALITY if q != metric]]),
                     hide_index=True, width="stretch")

if not_done:
    st.subheader("Failed or skipped models")
    st.dataframe(pd.DataFrame([{"Model": r["name"], "Status": r["status"], "Error": r["error"]} for r in not_done]),
                 hide_index=True, width="stretch")
warned = [(r["name"], r["warnings"]) for r in done if r.get("warnings")]
if warned:
    with st.expander(f"Training warnings ({len(warned)} models)"):
        for name, items in warned:
            st.markdown(f"**{name}**")
            ui.bullet_list(items)
if not done:
    st.stop()

# ----------------------------- charts -------------------------------------- #
st.subheader("Visual comparison")
sel_name = selected["name"] if selected else None
shown = table[table["Model"].isin(chosen)]
tabs = st.tabs(["Performance", "Training time", "Prediction latency", "Memory", "Model size", "Curves / diagnostics"])
with tabs[0]:
    options = [metric] + [q for q in QUALITY if q != metric]
    which = st.selectbox("Metric", options, format_func=lambda k: metrics_info[k]["label"])
    if which == metric:
        st.plotly_chart(charts.model_bar(shown, f"CV {metrics_info[metric]['label']}", "Cross-validation score (bars: ± 1 std)",
                                         selected=sel_name, higher_is_better=metrics_info[metric]["higher_is_better"],
                                         error="CV std"), width="stretch")
    else:
        st.plotly_chart(charts.model_bar(shown, metrics_info[which]["label"], "Validation score", selected=sel_name,
                                         higher_is_better=metrics_info[which]["higher_is_better"]), width="stretch")
with tabs[1]:
    st.plotly_chart(charts.model_bar(shown, "Train time (s)", "Training time on the training split", "s", sel_name, False),
                    width="stretch")
with tabs[2]:
    st.plotly_chart(charts.model_bar(shown, "Latency median (ms)", "Single-record prediction latency (median)", "ms",
                                     sel_name, False), width="stretch")
    st.plotly_chart(charts.model_bar(shown, "Predictions / s", "Batch throughput", "rows/s", sel_name, True), width="stretch")
with tabs[3]:
    st.plotly_chart(charts.model_bar(shown, "RAM increase (MB)", "Process memory increase while fitting", "MB", sel_name, False),
                    width="stretch")
    st.caption("Process RSS is approximate: it includes allocator effects and memory kept from earlier models. "
               "A value of 0 means no measurable increase.")
with tabs[4]:
    st.plotly_chart(charts.model_bar(shown, "Model size (MB)", "Serialised pipeline size (preprocessing + model)", "MB",
                                     sel_name, False), width="stretch")
with tabs[5]:
    visible = [r for r in done if r["name"] in chosen]
    focus_name = st.selectbox("Model for the detailed plots", [r["name"] for r in visible],
                              index=next((i for i, r in enumerate(visible) if r["run_id"] == selected_id), 0))
    focus = next(r for r in visible if r["name"] == focus_name)
    if problem == "classification":
        left, right = st.columns(2)
        left.plotly_chart(charts.roc_chart(visible, selected_id), width="stretch")
        right.plotly_chart(charts.pr_chart(visible, selected_id), width="stretch")
        without = [r["name"] for r in visible if not (r["details"].get("curves") or {}).get("roc")]
        if without:
            st.caption("No curve for: " + ", ".join(without) + " (no usable class scores).")
        left, right = st.columns(2)
        left.plotly_chart(charts.confusion_chart(focus["validation"]["confusion_matrix"],
                                                 f"Confusion matrix - {focus['name']} (validation)"), width="stretch")
        calibration = (focus["details"].get("curves") or {}).get("calibration")
        if calibration:
            right.plotly_chart(charts.calibration_chart(calibration, focus["name"]), width="stretch")
        cost = focus["details"].get("cost_analysis")
        if cost:
            st.markdown("**Cost of errors**")
            d = cost["default_decision"]
            k = st.columns(4)
            k[0].metric("False negatives", d["false_negatives"], help=f"cost {cost['false_negative_cost']} each")
            k[1].metric("False positives", d["false_positives"], help=f"cost {cost['false_positive_cost']} each")
            k[2].metric("Total cost (default decision)", ui.fmt(d["total_cost"], 1))
            k[3].metric("Cost if everyone is predicted negative", ui.fmt(cost["predict_all_negative_cost"], 1))
            if cost.get("threshold_curve"):
                st.plotly_chart(charts.cost_curve(cost), width="stretch")
                st.caption(cost["note"])
    else:
        left, right = st.columns(2)
        left.plotly_chart(charts.actual_vs_predicted(focus["details"]["points"], focus["name"]), width="stretch")
        right.plotly_chart(charts.residual_plot(focus["details"]["points"], focus["name"]), width="stretch")
    if focus.get("tuning"):
        t = focus["tuning"]
        st.markdown("**Tuning result**")
        if "improvement" in t:
            k = st.columns(4)
            k[0].metric("Baseline CV score", ui.fmt(t["baseline_cv_score"]))
            k[1].metric("Tuned CV score", ui.fmt(t["tuned_cv_score"]), delta=f"{t['improvement']:+.4f} improvement")
            k[2].metric("Tuning duration", f"{t['tuning_duration_s']:.1f} s")
            k[3].metric("Training-time increase", f"{t['training_time_increase_s']:+.1f} s")
            st.caption(t["caveat"])
        st.json({"strategy": t["strategy"], "candidates": t["n_candidates"], "best_params": t["best_params"]}, expanded=False)
    with st.expander(f"Preprocessing applied for {focus['name']}"):
        for group in focus.get("preprocessing", []):
            st.markdown(f"**{group['group']}** ({group['n_columns']} columns)")
            ui.bullet_list(group["steps"])

# ----------------------------- ranking ------------------------------------- #
st.subheader("Best model ranking")
with st.expander("Change priorities and re-rank (no retraining, test set not used)"):
    current = selection["weights"]
    w = st.columns(5)
    labels = {"performance": "Performance", "training_speed": "Training speed", "inference_speed": "Inference speed",
              "memory": "Memory", "model_size": "Model size"}
    new_weights = {k: w[i].slider(labels[k], 0.0, 1.0, float(round(current.get(k, 0.0), 2)), 0.05, key=f"w_{k}")
                   for i, k in enumerate(labels)}
    b = st.columns(3)
    new_basis = b[0].selectbox("Ranking basis", ["cv", "validation"], index=["cv", "validation"].index(selection["basis"]))
    gate_on = b[1].checkbox("Minimum quality requirement", value=selection.get("min_primary_score") is not None)
    gate = b[2].number_input("Threshold", value=float(selection.get("min_primary_score") or 0.5), format="%.4f") if gate_on else None
    preview, save = st.columns(2)
    body = {"basis": new_basis, "weights": new_weights, "min_primary_score": gate}
    if preview.button("Preview ranking"):
        ranking, error = ui.try_call(api.post, f"/api/experiments/{experiment['id']}/rerank", json=body)
        if error:
            st.error(error)
        else:
            st.session_state["preview_ranking"] = ranking
    if save.button("Save as the experiment's selection", type="primary"):
        _, error = ui.try_call(api.post, f"/api/experiments/{experiment['id']}/rerank", json={**body, "save": True})
        if error:
            st.error(error)
        else:
            st.session_state.pop("preview_ranking", None)
            st.rerun()

ranking = st.session_state.get("preview_ranking") if st.session_state.get("preview_ranking", {}).get("ranking") is not None \
    and st.session_state.get("experiment_id") == experiment["id"] else None
if ranking:
    st.info("Showing a preview with modified priorities (not saved).")
ranking = ranking or selection
st.markdown("**Weights:** " + " · ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in ranking["weights"].items()))
st.code(ranking["formula"], language=None)
if ranking["ranking"]:
    st.dataframe(pd.DataFrame([{
        "Rank": r["rank"], "Model": r["name"], "Weighted score": r["score"],
        f"{ranking['primary_metric_label']} ({ranking['basis']})": r["primary_score"],
        **{f"n({k.replace('_', ' ')})": v for k, v in r["normalized"].items()},
    } for r in ranking["ranking"]]), hide_index=True, width="stretch")
if ranking["excluded"]:
    st.markdown("**Not ranked**")
    ui.bullet_list([f"{e['name']}: {e['reason']}" for e in ranking["excluded"]])
explanation = ranking["explanation"]
st.markdown(f"**{explanation['summary']}**")
e1, e2 = st.columns(2)
with e1:
    st.markdown("Why it was selected")
    ui.bullet_list(explanation["why_selected"])
    st.markdown("Trade-offs and alternatives")
    ui.bullet_list(explanation["trade_offs"] + explanation["faster_or_smaller_alternatives"])
with e2:
    st.markdown("Why other models ranked lower")
    ui.bullet_list(explanation["why_others_ranked_lower"])
if explanation.get("meaningful_difference"):
    st.info(explanation["meaningful_difference"]["text"])
st.caption(explanation["disclaimer"])

# ----------------------------- register ------------------------------------ #
st.subheader("Register a model")
st.write("Registering refits the chosen pipeline on train + validation, evaluates it **once** on the untouched "
         "test split and stores it in the model registry with a new version number.")
if results.get("test_evaluations"):
    st.warning(f"The test set of this experiment has already been used {results['test_evaluations']} time(s). "
               "Do not pick between models by comparing their test results.")
with st.form("register"):
    names = [r["name"] for r in done]
    default_index = next((i for i, r in enumerate(done) if r["run_id"] == selected_id), 0)
    run_name = st.selectbox("Model to register", names, index=default_index)
    model_name = st.text_input("Registry name", value=f"{dataset['name']} - {results['target']}")
    f = st.columns(3)
    activate = f[0].checkbox("Activate for predictions", value=True)
    refit = f[1].checkbox("Refit on train + validation", value=True)
    threshold_mode = "default"
    custom_threshold = None
    if results.get("task") == "binary":
        threshold_mode = f[2].selectbox("Decision threshold", ["default", "cost-optimal (validation)", "custom"])
        custom_threshold = st.slider("Custom threshold", 0.01, 0.99, 0.5, 0.01) if threshold_mode == "custom" else None
    if st.form_submit_button("Evaluate on test set and register", type="primary"):
        run = next(r for r in done if r["name"] == run_name)
        response, error = ui.try_call(api.post, f"/api/experiments/{experiment['id']}/select-model", json={
            "run_id": run["run_id"], "model_name": model_name, "activate": activate,
            "refit_on_train_validation": refit, "decision_threshold": custom_threshold,
            "use_cost_optimal_threshold": threshold_mode.startswith("cost")})
        if error:
            st.error(error)
        else:
            st.session_state["last_registered"] = response

registered = st.session_state.get("last_registered")
if registered and registered["model"]["experiment_id"] == experiment["id"]:
    model = registered["model"]
    st.success(f"Registered '{model['name']}' version {model['version']} ({model['algorithm_name']})"
               + (" and activated it." if model["is_active"] else "."))
    for note in registered["notes"]:
        st.warning(note)
    test = model["test_results"]
    keys = [k for k in ([metric] + [q for q in QUALITY if q != metric]) if test.get(k) is not None][:6]
    cols = st.columns(len(keys))
    for col, key in zip(cols, keys):
        col.metric(f"Test {metrics_info[key]['label']}", ui.fmt(test[key]))
    st.caption(f"Final test evaluation on {test['n_test_samples']} rows the model never saw.")

with st.expander("Benchmark environment and dataset footprint"):
    env = results["environment"]
    st.json({k: v for k, v in env.items() if k != "disclaimer"}, expanded=False)
    d = results["dataset"]
    st.write(f"Dataset file on disk: {ui.fmt_bytes(d.get('file_size_bytes'))} · DataFrame in memory: "
             f"{d.get('dataframe_memory_mb')} MB · rows used: {d.get('n_rows_used'):,}")
    st.caption(env["disclaimer"])
report, _ = ui.try_call(api.get, f"/api/experiments/{experiment['id']}/report")
if report:
    st.download_button("Download benchmark report (Markdown)", report, file_name=f"benchmark_{experiment['id'][:8]}.md")

ui.footer()
