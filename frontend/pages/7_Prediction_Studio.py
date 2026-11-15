import io

import pandas as pd
import streamlit as st

from components import api, ui

ui.page("Prediction Studio", "Score new records with an active model")
dataset = ui.select_dataset()
models = ui.call(api.get, "/api/models", dataset_id=dataset["id"])
if not models:
    st.info("This dataset has no registered model. Register one from **Model Benchmark**.")
    st.stop()
labels = {m["id"]: f"{m['name']} v{m['version']} · {m['algorithm_name']}" + (" · active" if m["is_active"] else " · inactive")
          for m in models}
ordered = sorted(models, key=lambda m: not m["is_active"])
model_id = st.selectbox("Model", [m["id"] for m in ordered], format_func=labels.get)
model = ui.call(api.get, f"/api/models/{model_id}")
st.markdown(f"**Model:** {model['name']} · **version** {model['version']} · **algorithm** {model['algorithm_name']} · "
            f"**target** `{model['target']}` ({model['problem_type']})")
if not model["is_active"]:
    st.warning("This model is inactive and cannot serve predictions.")
    if st.button("Activate this model", type="primary"):
        ui.call(api.post, f"/api/models/{model_id}/activate")
        st.rerun()
    st.stop()

MISSING = "(missing)"
schema = model["feature_schema"]


def show_result(result: dict) -> None:
    for warning in result["warnings"]:
        st.warning(warning)
    prediction = result["predictions"][0]
    if result["problem_type"] == "classification":
        c = st.columns(3)
        c[0].metric("Predicted class", prediction["predicted_class"])
        if prediction["probabilities"]:
            c[1].metric("Estimated probability of that class", f"{prediction['confidence']:.1%}")
            if result["decision_threshold"] is not None:
                c[2].metric(f"Threshold for '{result['positive_class']}'", f"{result['decision_threshold']:.2f}")
            probs = pd.DataFrame({"class": list(prediction["probabilities"]),
                                  "estimated probability": list(prediction["probabilities"].values())})
            st.dataframe(probs, hide_index=True, column_config={"estimated probability": st.column_config.ProgressColumn(
                "estimated probability", min_value=0.0, max_value=1.0, format="%.3f")})
    else:
        unit = f" {result['output_unit']}" if result.get("output_unit") else ""
        st.metric(f"Predicted {result['target']}", f"{prediction['prediction']:,.4f}{unit}")
    st.caption(f"{result['caveat']} · model {result['model_name']} v{result['model_version']} "
               f"({result['algorithm']}) · {result['latency_ms']:.1f} ms")


tab_single, tab_batch = st.tabs(["Single record", "Batch (CSV / XLSX)"])
with tab_single:
    with st.form("predict"):
        record = {}
        columns = st.columns(3)
        for i, feature in enumerate(schema):
            col = columns[i % 3]
            name = feature["name"]
            if feature["kind"] == "numeric":
                default = feature.get("median")
                if feature.get("integer"):
                    value = col.number_input(name, value=int(default) if default is not None else None, step=1,
                                             help=f"training range {feature.get('min')} - {feature.get('max')}")
                else:
                    value = col.number_input(name, value=float(default) if default is not None else None, format="%.4f",
                                             help=f"training range {feature.get('min')} - {feature.get('max')}")
                record[name] = value
            elif feature.get("categories") and not feature.get("categories_truncated"):
                options = feature["categories"] + [MISSING]
                value = col.selectbox(name, options, help=f"{feature['n_categories']} known categories")
                record[name] = None if value == MISSING else value
            else:
                value = col.text_input(name, value=feature.get("most_frequent") or "",
                                       help="Free text: too many categories to list. Unknown values are handled.")
                record[name] = value or None
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        result, error = ui.try_call(api.post, f"/api/models/{model_id}/predict", json={"record": record})
        if error:
            st.error(error)
        else:
            show_result(result)

with tab_batch:
    st.write("Upload a file containing these feature columns (extra columns are kept in the output and ignored by the model):")
    st.code(", ".join(f["name"] for f in schema), language=None)
    template = pd.DataFrame([{f["name"]: (f.get("median") if f["kind"] == "numeric" else f.get("most_frequent")) for f in schema}])
    st.download_button("Download a one-row template (CSV)", template.to_csv(index=False), file_name="template.csv")
    batch = st.file_uploader("Batch file", type=["csv", "xlsx"], key="batch")
    if batch is not None and st.button("Predict batch", type="primary"):
        response, error = ui.try_call(api.upload, f"/api/models/{model_id}/predict-batch", batch.name, batch.getvalue(),
                                      raw=True, output="csv")
        if error:
            st.error(error)
        else:
            st.session_state["batch_csv"] = response.text
    if st.session_state.get("batch_csv"):
        out = pd.read_csv(io.StringIO(st.session_state["batch_csv"]))
        st.success(f"{len(out):,} predictions.")
        st.dataframe(out.head(200), hide_index=True, width="stretch")
        st.download_button("Export predictions (CSV)", st.session_state["batch_csv"], file_name="predictions.csv",
                           mime="text/csv")
        if model["problem_type"] == "classification":
            st.caption("Probabilities are model estimates, not guarantees.")

ui.footer()
