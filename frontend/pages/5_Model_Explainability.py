import streamlit as st

from components import api, charts, ui

ui.page("Model Explainability", "Which features does a model rely on, and why was it selected?")
dataset = ui.select_dataset()
experiment = ui.select_experiment(dataset["id"])
results = ui.call(api.get_results, experiment["id"], False)
done = [r for r in results["runs"] if r["status"] == "completed"]
if not done:
    st.info("This experiment has no successfully trained model.")
    st.stop()
selected_id = results["selection"]["selected_run_id"]
c1, c2 = st.columns([3, 1])
name = c1.selectbox("Model", [r["name"] for r in done],
                    index=next((i for i, r in enumerate(done) if r["run_id"] == selected_id), 0))
with_shap = c2.checkbox("Compute SHAP (optional)", help="Requires the optional 'shap' package; tree models only.")
run = next(r for r in done if r["name"] == name)

with st.spinner("Computing explanations on the validation split…"):
    exp = ui.call(api.get, f"/api/experiments/{experiment['id']}/explain", run_id=run["run_id"], shap=with_shap)

if exp["selected"]:
    st.markdown(f"<div class='selected-box'><b>Model selection explanation</b><br>"
                f"{exp['selection_explanation']['summary']}</div>", unsafe_allow_html=True)
    with st.expander("Details of the selection"):
        ui.bullet_list(exp["selection_explanation"]["why_selected"])
        ui.bullet_list(exp["selection_explanation"]["faster_or_smaller_alternatives"])
        st.caption(exp["selection_explanation"]["disclaimer"])
else:
    st.caption("This is not the automatically selected model of the experiment.")

if exp["sensitive_features"]:
    st.warning("Sensitive or proxy features are used by this model and should be reviewed for discriminatory "
               "effects: " + ", ".join(f"{s['column']} ({s['category']})" for s in exp["sensitive_features"]))

tabs = st.tabs(["Permutation importance", "Model-specific importance", "SHAP", "Limitations"])
with tabs[0]:
    perm = exp["permutation_importance"]
    if perm.get("features"):
        st.plotly_chart(charts.importance_bar(perm["features"], "Permutation importance (validation split)",
                                              f"Drop in {exp['metric_label']} when the feature is shuffled"),
                        width="stretch")
        st.caption(perm["description"] + f" Computed on {exp['n_rows_used']} validation rows.")
    else:
        st.error(perm.get("error", "Not available."))
with tabs[1]:
    shown = False
    if exp["native_importance"] and exp["native_importance"].get("features"):
        st.plotly_chart(charts.importance_bar(exp["native_importance"]["features"], "Tree-based feature importance",
                                              "Impurity-based importance"), width="stretch")
        st.caption(exp["native_importance"]["description"])
        shown = True
    if exp["coefficients"]:
        st.plotly_chart(charts.importance_bar(exp["coefficients"]["features"], "Linear model coefficients",
                                              "Coefficient (standardised inputs)"), width="stretch")
        st.caption(exp["coefficients"]["description"])
        shown = True
    if not shown:
        st.info("This algorithm exposes neither tree importances nor linear coefficients. Use permutation importance.")
with tabs[2]:
    shap = exp["shap"]
    if shap.get("available"):
        st.plotly_chart(charts.importance_bar(shap["features"], "Mean |SHAP value|", "Mean absolute SHAP value"),
                        width="stretch")
        st.caption(shap["description"])
    else:
        st.info(shap.get("message", "SHAP not available."))
with tabs[3]:
    ui.bullet_list(exp["limitations"])
    if exp["correlation_warnings"]:
        st.markdown("**Correlated features in this dataset**")
        for warning in exp["correlation_warnings"]:
            st.warning(warning)

ui.footer()
