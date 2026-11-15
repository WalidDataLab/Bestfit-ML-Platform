import pandas as pd
import streamlit as st

from components import api, charts, ui

ui.page("Data Analysis", "Automatic profile of the selected dataset")
dataset = ui.select_dataset()
profile = ui.call(api.get, f"/api/datasets/{dataset['id']}/profile")

c = st.columns(5)
c[0].metric("Numeric columns", len(profile["numeric_columns"]))
c[1].metric("Categorical columns", len(profile["categorical_columns"]) + len(profile["boolean_columns"]))
c[2].metric("Date columns", len(profile["datetime_columns"]))
c[3].metric("Duplicated rows", f"{profile['duplicate_rows']:,}")
c[4].metric("Missing cells", f"{profile['total_missing_cells']:,}")

st.subheader("Data quality warnings")
if profile["quality_warnings"]:
    for warning in profile["quality_warnings"]:
        st.warning(warning)
else:
    st.success("No data quality issue detected by the automatic checks.")

tab_missing, tab_types, tab_target, tab_corr, tab_out = st.tabs(
    ["Missing values", "Feature types", "Target", "Correlations", "Outliers"])
cols = pd.DataFrame(profile["columns"])

with tab_missing:
    missing = cols[cols["missing"] > 0].sort_values("missing_pct", ascending=False)
    if missing.empty:
        st.success("No missing value.")
    else:
        st.plotly_chart(charts.simple_bar(missing["name"].tolist(), missing["missing_pct"].tolist(),
                                          "Missing values by column", "% of rows missing", horizontal=True),
                        width="stretch")
        st.caption("Missing values are imputed inside the model pipeline using statistics from the training rows only.")

with tab_types:
    kinds = cols["kind"].value_counts()
    left, right = st.columns([1, 2])
    left.plotly_chart(charts.simple_bar(kinds.index.tolist(), kinds.values.tolist(), "Columns by type", "", "Columns"),
                      width="stretch")
    flagged = cols[cols["flags"].apply(len) > 0].copy()
    flagged["flags"] = flagged["flags"].apply(", ".join)
    right.markdown("**Flagged columns**")
    if flagged.empty:
        right.write("None.")
    else:
        right.dataframe(flagged[["name", "kind", "unique", "missing_pct", "flags"]], hide_index=True, width="stretch")
    if profile["duplicate_columns"]:
        st.write("Duplicate columns:", ", ".join(f"{d['column']} = {d['duplicate_of']}" for d in profile["duplicate_columns"]))
    if profile["sensitive_columns"]:
        st.warning("Sensitive or proxy attributes to review for fairness: "
                   + ", ".join(f"{s['column']} ({s['category']})" for s in profile["sensitive_columns"]))

with tab_target:
    analysis = profile.get("target_analysis")
    if not analysis:
        st.info("No target selected yet (Dataset Manager).")
    elif analysis["problem_type"] == "classification":
        dist = pd.DataFrame(analysis["distribution"])
        st.plotly_chart(charts.simple_bar(dist["class"].astype(str).tolist(), dist["count"].tolist(),
                                          f"Distribution of '{analysis['target']}'", "Class", "Rows"), width="stretch")
        imb = analysis["imbalance"]
        m = st.columns(3)
        m[0].metric("Classes", analysis["n_classes"])
        m[1].metric("Minority class", f"{imb['minority_class']} ({imb['minority_pct']}%)")
        m[2].metric("Largest / smallest", ui.fmt(imb["imbalance_ratio"], 2))
        for warning in analysis["warnings"]:
            st.warning(warning)
    elif analysis.get("histogram"):
        st.plotly_chart(charts.histogram_from_bins(analysis["histogram"], f"Distribution of '{analysis['target']}'"),
                        width="stretch")
        st.dataframe(pd.DataFrame([analysis["summary"]]), hide_index=True)
        for warning in analysis["warnings"]:
            st.warning(warning)

with tab_corr:
    if profile.get("correlations"):
        st.plotly_chart(charts.correlation_heatmap(profile["correlations"]), width="stretch")
        st.caption("Strongly correlated features make individual feature importances unreliable. "
                   "Only the first 30 numeric columns are shown.")
    else:
        st.info("At least two numeric columns are needed.")

with tab_out:
    if "outliers_iqr" in cols.columns and cols["outliers_iqr"].fillna(0).sum() > 0:
        out = cols[cols["outliers_iqr"].fillna(0) > 0].sort_values("outliers_pct", ascending=False)
        st.plotly_chart(charts.simple_bar(out["name"].tolist(), out["outliers_pct"].tolist(),
                                          "Values outside the Tukey fences (1.5 × IQR)", "% of rows", horizontal=True),
                        width="stretch")
        st.caption("Informational only: outliers are never removed automatically. Heavy-tailed columns (amounts, "
                   "counts) naturally show many points outside the fences.")
    else:
        st.info("No numeric column has values outside the 1.5 × IQR fences.")

ui.footer()
