import pandas as pd
import streamlit as st

from components import api, ui

ui.page("API Documentation", "Everything the web interface does is available through the REST API")
base = api.PUBLIC_API_URL
st.markdown(f"Interactive documentation (Swagger UI): [{base}/docs]({base}/docs) · ReDoc: [{base}/redoc]({base}/redoc) · "
            f"OpenAPI schema: [{base}/openapi.json]({base}/openapi.json)")
info, error = ui.try_call(api.get, "/api/system/info")
if info:
    st.caption(f"Authentication: {info['authentication']} · limits: {info['limits']}")

st.subheader("Endpoints")
ENDPOINTS = [
    ("POST", "/api/datasets/upload", "Upload a CSV / XLSX file (multipart field 'file')"),
    ("GET", "/api/datasets", "List datasets"),
    ("GET", "/api/datasets/{dataset_id}", "Dataset metadata"),
    ("PATCH", "/api/datasets/{dataset_id}", "Rename, set excluded columns"),
    ("DELETE", "/api/datasets/{dataset_id}", "Delete a dataset (force=true also deletes its models)"),
    ("GET", "/api/datasets/{dataset_id}/profile", "Profile and data-quality warnings"),
    ("POST", "/api/datasets/{dataset_id}/target", "Select the target, detect / override the task type"),
    ("POST", "/api/datasets/{dataset_id}/train", "Start an experiment (returns 202, runs in the background)"),
    ("GET", "/api/experiments/{experiment_id}", "Status and progress"),
    ("GET", "/api/experiments/{experiment_id}/results", "Benchmark results, ranking and explanation"),
    ("GET", "/api/experiments/{experiment_id}/report", "Markdown report"),
    ("POST", "/api/experiments/{experiment_id}/rerank", "Re-rank with other weights"),
    ("GET", "/api/experiments/{experiment_id}/explain", "Feature importance for one model"),
    ("POST", "/api/experiments/{experiment_id}/select-model", "Final test evaluation + save to the registry"),
    ("GET", "/api/models", "List registered models"),
    ("GET", "/api/models/{model_id}", "Model metadata, metrics, feature schema"),
    ("POST", "/api/models/{model_id}/activate", "Activate (one active model per dataset)"),
    ("POST", "/api/models/{model_id}/deactivate", "Deactivate"),
    ("DELETE", "/api/models/{model_id}", "Delete (confirm=true required)"),
    ("POST", "/api/models/{model_id}/predict", "Predict one record or a list of records"),
    ("POST", "/api/models/{model_id}/predict-batch", "Predict a CSV / XLSX file (output=json|csv)"),
    ("GET", "/api/algorithms", "Algorithms, objectives, metric definitions"),
    ("GET", "/api/stats", "Dashboard counters"),
    ("GET", "/api/health", "Liveness probe"),
]
st.dataframe(pd.DataFrame(ENDPOINTS, columns=["Method", "Path", "Purpose"]), hide_index=True, width="stretch")

st.subheader("Request examples")
st.markdown("**1. Upload a dataset**")
st.code(f'curl -F "file=@examples/credit_default_synthetic.csv" {base}/api/datasets/upload', language="bash")
st.code('{"id": "3f0c…", "name": "credit_default_synthetic", "n_rows": 5000, "n_columns": 25,\n'
        ' "quality_warnings": ["Possible identifier columns …"], "suggested_exclusions": [{"column": "ID", "reason": "possible identifier"}]}',
        language="json")
st.markdown("**2. Select the target**")
st.code(f"curl -X POST {base}/api/datasets/$DATASET_ID/target -H 'Content-Type: application/json' \\\n"
        "  -d '{\"target\": \"default payment next month\"}'", language="bash")
st.markdown("**3. Start training and poll progress**")
st.code(f"curl -X POST {base}/api/datasets/$DATASET_ID/train -H 'Content-Type: application/json' \\\n"
        "  -d '{\"primary_metric\": \"pr_auc\", \"positive_class\": \"1\", \"cv_folds\": 5,\n"
        "       \"algorithms\": [\"logistic_regression\", \"random_forest\", \"hist_gradient_boosting\"],\n"
        "       \"cost\": {\"enabled\": true, \"false_negative_cost\": 5, \"false_positive_cost\": 1}}'\n"
        f"curl {base}/api/experiments/$EXPERIMENT_ID", language="bash")
st.code('{"id": "9a1e…", "status": "running", "progress": 0.33, "message": "Training Random Forest (2/3)"}', language="json")
st.markdown("**4. Register the selected model (final test evaluation)**")
st.code(f"curl -X POST {base}/api/experiments/$EXPERIMENT_ID/select-model -H 'Content-Type: application/json' -d '{{}}'",
        language="bash")
st.markdown("**5. Predict**")
st.code(f"curl -X POST {base}/api/models/$MODEL_ID/predict -H 'Content-Type: application/json' \\\n"
        "  -d '{\"record\": {\"LIMIT_BAL\": 50000, \"SEX\": 2, \"AGE\": 31, \"PAY_0\": 2, \"…\": \"all other features\"}}'",
        language="bash")
st.code('{"model_name": "credit - default payment next month", "model_version": 1, "n_records": 1,\n'
        ' "predictions": [{"predicted_class": "1", "probabilities": {"0": 0.38, "1": 0.62}, "confidence": 0.62}],\n'
        ' "decision_threshold": 0.5, "positive_class": "1", "warnings": [],\n'
        ' "caveat": "Probabilities are model estimates, not guarantees. …"}', language="json")
st.code(f'curl -F "file=@new_clients.csv" "{base}/api/models/$MODEL_ID/predict-batch?output=csv" -o predictions.csv',
        language="bash")
st.caption("The JSON bodies above are shortened illustrations of the response format, not measured results. "
           "If AUTOML_API_KEY is set on the server, add  -H 'X-API-Key: <key>'  to every call.")

ui.footer()
