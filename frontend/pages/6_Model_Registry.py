import pandas as pd
import streamlit as st

from components import api, ui

ui.page("Model Registry", "Saved models, versions, activation and metadata")
dataset = ui.select_dataset(required=False)
scope = ui._controls().radio("Show models of", ["Selected dataset", "All datasets"]) if dataset else "All datasets"
models = ui.call(api.get, "/api/models", dataset_id=dataset["id"] if dataset and scope == "Selected dataset" else None)
if not models:
    st.info("No registered model yet. Register one from **Model Benchmark**.")
    st.stop()

st.dataframe(pd.DataFrame([{
    "Active": "●" if m["is_active"] else "", "Name": m["name"], "Version": m["version"],
    "Algorithm": m["algorithm_name"], "Task": m["problem_type"], "Target": m["target"],
    "Size": ui.fmt_bytes(m["size_bytes"]), "Created (UTC)": m["created_at"][:19].replace("T", " "), "Model ID": m["id"],
} for m in models]), hide_index=True, width="stretch")

labels = {m["id"]: f"{m['name']} v{m['version']} · {m['algorithm_name']}" + (" · active" if m["is_active"] else "") for m in models}
model_id = st.selectbox("Model", list(labels), format_func=labels.get)
model = ui.call(api.get, f"/api/models/{model_id}")

a = st.columns(4)
a[0].metric("Status", "Active" if model["is_active"] else "Inactive")
a[1].metric("Version", model["version"])
a[2].metric("Stored size", ui.fmt_bytes(model["size_bytes"]))
a[3].metric("Decision threshold", ui.fmt(model["decision_threshold"], 2) if model["decision_threshold"] is not None else "n/a")

b = st.columns(3)
if model["is_active"]:
    if b[0].button("Deactivate"):
        ui.call(api.post, f"/api/models/{model_id}/deactivate")
        st.rerun()
else:
    if b[0].button("Activate", type="primary", help="Deactivates the other models of the same dataset."):
        ui.call(api.post, f"/api/models/{model_id}/activate")
        st.rerun()
confirm = b[1].checkbox("Confirm deletion", key=f"confirm_{model_id}")
if b[2].button("Delete model", disabled=not confirm):
    ui.call(api.delete, f"/api/models/{model_id}", confirm=True)
    st.rerun()

st.markdown(f"**Selection reason:** {model['selection_reason']}")


def scalar_metrics(block: dict | None) -> dict:
    return {k: v for k, v in (block or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


tabs = st.tabs(["Metrics", "Resources", "Feature schema", "Hyper-parameters", "Preprocessing", "Compare versions"])
with tabs[0]:
    cv = {k: v["mean"] for k, v in (model["cv_results"] or {}).get("metrics", {}).items() if v.get("mean") is not None}
    frame = pd.DataFrame({"Cross-validation (mean)": cv, "Validation": scalar_metrics(model["validation_results"]),
                          "Test (final)": scalar_metrics(model["test_results"])})
    st.dataframe(frame.drop(index=["n_test_samples"], errors="ignore"), width="stretch")
    st.caption("The test column was computed once, after the model had been chosen.")
with tabs[1]:
    st.json(model["resources"], expanded=True)
with tabs[2]:
    st.dataframe(pd.DataFrame(model["feature_schema"]).astype(str), hide_index=True, width="stretch")
with tabs[3]:
    st.json(model["hyperparameters"], expanded=True)
with tabs[4]:
    for group in model["preprocessing"] or []:
        st.markdown(f"**{group['group']}** ({group['n_columns']} columns)")
        ui.bullet_list(group["steps"])
    st.caption(f"Checksum (SHA-256): {model['sha256']} · registry path: {model['path']}")
with tabs[5]:
    others = [m for m in models if m["problem_type"] == model["problem_type"]]
    picked = st.multiselect("Versions to compare", [m["id"] for m in others], default=[m["id"] for m in others][:4],
                            format_func=labels.get)
    if picked:
        comparison = {}
        for mid in picked:
            detail = ui.call(api.get, f"/api/models/{mid}")
            comparison[labels[mid]] = {**{f"test {k}": v for k, v in scalar_metrics(detail["test_results"]).items()
                                         if k != "n_test_samples"},
                                       "train time (s)": detail["resources"].get("train_time_s"),
                                       "latency median (ms)": detail["resources"].get("single_latency_median_ms"),
                                       "model size (MB)": detail["resources"].get("model_size_mb")}
        st.dataframe(pd.DataFrame(comparison), width="stretch")
        st.caption("Test metrics of different experiments are only comparable when they share the same test split.")

ui.footer()
