"""Home dashboard: project identity, live counters and workflow."""
import pandas as pd
import streamlit as st

from components import api, branding as b, ui

ui.page("Home", show_title=False)

# ----------------------------- hero ---------------------------------------- #
st.markdown(f"""
<div class="hero">
  <div class="badges">
    <span class="badge green">● Open source · {b.LICENSE} License</span>
    <span class="badge">Tabular classification &amp; regression</span>
    <span class="badge">FastAPI · scikit-learn · Streamlit</span>
  </div>
  <h1>{b.APP_NAME}</h1>
  <div class="tagline">{b.TAGLINE}</div>
  <p class="subtitle">{b.SUBTITLE}</p>
</div>
""", unsafe_allow_html=True)
st.write("")

# ----------------------------- live numbers -------------------------------- #
stats, error = ui.try_call(api.get, "/api/stats")
if error:
    st.error(error)
    st.info(f"Start the backend first: `uvicorn backend.app.main:app --port 8000` (expected at {api.API_URL}).")
    ui.footer()
    st.stop()

st.subheader("Platform activity")
cols = st.columns(5)
cols[0].metric("Datasets", stats["datasets"])
cols[1].metric("Experiments", stats["experiments"])
cols[2].metric("Models benchmarked", stats["trained_models"])
cols[3].metric("Registered models", stats["registered_models"])
cols[4].metric("Active models", stats["active_models"], help="Deployed for predictions")

# ----------------------------- how it works -------------------------------- #
st.subheader("How it works")
steps = [
    ("Upload", "CSV or Excel. The data is profiled automatically: types, gaps, duplicates, IDs, leakage risks."),
    ("Target", "Pick the column to predict. Classification or regression is detected, and you can override it."),
    ("Benchmark", "Every suitable algorithm is trained and cross-validated under identical conditions."),
    ("Choose", "Compare quality, speed, memory and size. The winner is explained with measured numbers."),
    ("Deploy", "Register the pipeline and predict one record or a whole file, from the UI or the REST API."),
]
for col, (i, (title, text)) in zip(st.columns(5), enumerate(steps, start=1)):
    col.markdown(f"<div class='step'><div class='num'>{i}</div><div class='title'>{title}</div>"
                 f"<div class='text'>{text}</div></div>", unsafe_allow_html=True)

# ----------------------------- recent experiments -------------------------- #
st.subheader("Recent experiments")
recent = stats["recent_experiments"]
if recent:
    table = pd.DataFrame([{
        "Started": (e["created_at"] or "")[:19].replace("T", " "), "Dataset": e["dataset_name"],
        "Target": e["target"], "Status": e["status"], "Progress": round(100 * (e["progress"] or 0)),
        "Message": e["message"]} for e in recent])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Progress": st.column_config.ProgressColumn("Progress", min_value=0, max_value=100, format="%d%%")})
else:
    st.info("No experiment yet. Start with **Dataset Manager** in the sidebar.")

st.caption(f"Backend: {api.API_URL} · {stats['predictions']:,} predictions served · "
           "Benchmark numbers depend on the hardware and dataset; the test split is never used to choose a model.")
ui.footer()
