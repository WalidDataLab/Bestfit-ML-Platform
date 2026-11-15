import pandas as pd
import streamlit as st

from components import api, charts, ui

ui.page("Dataset Manager", "Upload tabular data, choose the target and decide which columns are features")

with st.expander("Upload a new dataset", expanded=not ui.try_call(api.get, "/api/datasets")[0]):
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("CSV or Excel (.xlsx) file", type=["csv", "xlsx"])
        name = st.text_input("Dataset name (optional)")
        if st.form_submit_button("Upload", type="primary") and file is not None:
            result, error = ui.try_call(api.upload, "/api/datasets/upload", file.name, file.getvalue(),
                                        data={"name": name} if name else None)
            if error:
                st.error(f"Upload failed: {error}")
            else:
                st.session_state["dataset_id"] = result["id"]
                st.success(f"Uploaded '{result['name']}': {result['n_rows']:,} rows × {result['n_columns']} columns.")
                st.rerun()

dataset = ui.select_dataset()
profile = ui.call(api.get, f"/api/datasets/{dataset['id']}/profile")

c = st.columns(5)
c[0].metric("Rows", f"{profile['n_rows']:,}")
c[1].metric("Columns", profile["n_columns"])
c[2].metric("File size", ui.fmt_bytes(profile["file_size_bytes"]))
c[3].metric("Memory (DataFrame)", ui.fmt_bytes(profile["memory_bytes"]))
c[4].metric("Missing cells", f"{profile['total_missing_cells']:,}")
st.caption(f"File: {dataset['original_filename']} · uploaded {dataset['upload_timestamp'][:19].replace('T', ' ')} UTC · "
           f"read with {dataset.get('read_info')}")

tab_preview, tab_columns, tab_stats = st.tabs(["First 10 rows", "Columns and types", "Descriptive statistics"])
with tab_preview:
    st.dataframe(pd.DataFrame(profile["preview"]), hide_index=True, width="stretch")
with tab_columns:
    cols = pd.DataFrame(profile["columns"])
    cols["flags"] = cols["flags"].apply(", ".join)
    st.dataframe(cols[["name", "kind", "dtype", "unique", "missing", "missing_pct", "flags"]], hide_index=True,
                 width="stretch")
with tab_stats:
    st.dataframe(pd.DataFrame(profile["statistics"]).astype(str).replace({"None": ""}), hide_index=True, width="stretch")

if profile["quality_warnings"]:
    with st.expander(f"Data quality warnings ({len(profile['quality_warnings'])})", expanded=True):
        ui.bullet_list(profile["quality_warnings"])

# ----------------------------- target ------------------------------------- #
st.subheader("Target and task type")
columns = [c["name"] for c in profile["columns"]]
left, right = st.columns(2)
current_target = dataset.get("selected_target")
target = left.selectbox("Target column", columns, index=columns.index(current_target) if current_target in columns else len(columns) - 1)
type_options = {"Detect automatically": None, "Classification": "classification", "Regression": "regression"}
task_choice = right.selectbox("Task type", list(type_options), help="Override the automatic detection if it is wrong.")
if st.button("Analyse and save target", type="primary"):
    _, error = ui.try_call(api.post, f"/api/datasets/{dataset['id']}/target",
                           json={"target": target, "problem_type": type_options[task_choice]})
    if error:
        st.error(error)
    else:
        st.rerun()

analysis = profile.get("target_analysis")
if analysis:
    a = st.columns(4)
    a[0].metric("Selected target", analysis["target"])
    a[1].metric("Task type", analysis["problem_type"].capitalize(),
                help="Detected: " + analysis["detected_problem_type"] + f" (confidence {analysis['confidence']})")
    if analysis["problem_type"] == "classification":
        a[2].metric("Classes", analysis["n_classes"])
        a[3].metric("Smallest class", f"{analysis['imbalance']['minority_pct']}%")
        dist = pd.DataFrame(analysis["distribution"])
        st.plotly_chart(charts.simple_bar(dist["class"].astype(str).tolist(), dist["count"].tolist(),
                                          "Target distribution", "Class", "Rows"), width="stretch")
    elif analysis.get("summary"):
        a[2].metric("Mean", ui.fmt(analysis["summary"]["mean"], 3))
        a[3].metric("Std", ui.fmt(analysis["summary"]["std"], 3))
        st.plotly_chart(charts.histogram_from_bins(analysis["histogram"], "Target distribution"), width="stretch")
    st.caption("Why this task type: " + " ".join(analysis["detection_reasons"]))
    for warning in analysis["warnings"]:
        st.warning(warning)

    # ------------------------- feature exclusion --------------------------- #
    st.subheader("Columns excluded from the features")
    reasons = {s["column"]: s["reason"] for s in analysis.get("suggested_exclusions", [])}
    saved = dataset.get("excluded_columns")
    default = saved if saved is not None else list(reasons)
    feature_candidates = [c for c in columns if c != analysis["target"]]
    excluded = st.multiselect(
        "Exclude ID columns, irrelevant columns, leakage columns and anything unavailable at prediction time",
        feature_candidates, default=[c for c in default if c in feature_candidates])
    if reasons:
        st.caption("Suggested: " + "; ".join(f"{c} ({r})" for c, r in reasons.items()))
    if saved is None:
        st.info("Exclusions are not saved yet. Nothing is removed without your confirmation.")
    if st.button("Save excluded columns"):
        _, error = ui.try_call(api.patch, f"/api/datasets/{dataset['id']}", json={"excluded_columns": excluded})
        if error:
            st.error(error)
        else:
            st.success(f"Saved. {len(feature_candidates) - len(excluded)} feature columns remain.")
    with st.expander("Why target leakage is dangerous"):
        st.write(analysis["leakage_explanation"])
else:
    st.info("Select the target column to continue.")

st.divider()
with st.expander("Delete this dataset"):
    st.write("Deletes the file, its experiments and (if confirmed) its registered models.")
    confirm = st.checkbox("I understand this cannot be undone")
    if st.button("Delete dataset", disabled=not confirm):
        _, error = ui.try_call(api.delete, f"/api/datasets/{dataset['id']}", force=True)
        if error:
            st.error(error)
        else:
            st.session_state.pop("dataset_id", None)
            st.rerun()

ui.footer()
