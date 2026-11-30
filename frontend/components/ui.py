"""Shared page chrome, theme, selectors and formatting helpers."""
from __future__ import annotations

import html


import streamlit as st

from . import api, branding

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px;}
h1 {font-weight: 800 !important; letter-spacing: -0.02em;}
h2, h3 {font-weight: 700 !important; letter-spacing: -0.01em;}

/* metric cards */
div[data-testid="stMetric"] {
  background: #ffffff; border: 1px solid #e6eaf0; border-radius: 14px; padding: 14px 18px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 4px 14px rgba(16,24,40,.04);
}
div[data-testid="stMetricLabel"] p {color: #5b6676; font-weight: 600; font-size: .82rem; text-transform: uppercase; letter-spacing: .04em;}
div[data-testid="stMetricValue"] {color: #0f2742; font-weight: 700; font-size: 1.55rem;}
div[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.25;}

/* tabs, buttons, expanders, tables */
.stTabs [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #e6eaf0;}
.stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 8px 8px 0 0; font-weight: 600;}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
  border-radius: 10px; font-weight: 600; padding: .45rem 1.1rem; transition: all .15s ease;
}
.stButton button:hover, .stFormSubmitButton button:hover {transform: translateY(-1px); box-shadow: 0 4px 12px rgba(31,95,153,.18);}
div[data-testid="stExpander"] {border-radius: 12px; border: 1px solid #e6eaf0;}
div[data-testid="stDataFrame"] {border-radius: 10px; overflow: hidden;}

/* sidebar */
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #f7f9fc 0%, #eef3f9 100%); border-right: 1px solid #e3e8ef;}
.side-card {margin-top: .9rem; padding: 12px 14px; border-radius: 12px; background: #fff; border: 1px solid #e3e8ef;
  font-size: .82rem; color: #4a5565; line-height: 1.5;}
.side-card .label {font-size: .68rem; font-weight: 700; color: #7a8594; letter-spacing: .1em; text-transform: uppercase; margin-bottom: 4px;}
.side-card .name {font-size: 1rem; font-weight: 700; color: #0f2742;}
.side-card .name a {color: #0f2742;}
.side-card ul {margin: 2px 0 0 0; padding-left: 16px;}
.side-card li {margin: 3px 0;}
.side-card a {color: #1f5f99; text-decoration: none; font-weight: 600;}
.side-card a:hover {text-decoration: underline;}
.side-logo {margin-top: .9rem;}

/* highlighted selected model */
.selected-box {border-left: 5px solid #1f5f99; background: linear-gradient(90deg, rgba(31,95,153,.10), rgba(31,95,153,.02));
  padding: 14px 18px; border-radius: 10px; margin-bottom: 14px;}
.small-note {color: #7a8594; font-size: .85rem;}

/* home page */
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 42px 46px 38px;
  background: radial-gradient(1200px 400px at 85% -10%, rgba(120,190,255,.35), transparent 60%),
              linear-gradient(135deg, #0f2742 0%, #163d66 55%, #1f5f99 100%);
  color: #fff; box-shadow: 0 18px 40px rgba(15,39,66,.25);}
.hero .badges {display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px;}
.hero .badge {display: inline-flex; align-items: center; gap: 6px; font-size: .78rem; font-weight: 600; letter-spacing: .03em;
  padding: 5px 12px; border-radius: 999px; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25);}
.hero .badge.green {background: rgba(46,204,113,.18); border-color: rgba(46,204,113,.55);}
.hero h1 {color: #fff; font-size: 3rem; margin: 0 0 6px 0; line-height: 1.05;}
.hero .tagline {font-size: 1.45rem; font-weight: 600; color: #cfe6ff; margin: 6px 0 14px 0; line-height: 1.3;}
.hero .subtitle {font-size: 1.02rem; color: rgba(255,255,255,.85); max-width: 760px; line-height: 1.6; margin: 0;}

.step {border-radius: 14px; background: #fff; border: 1px solid #e6eaf0; padding: 16px 18px; height: 100%;
  box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.step .num {display: inline-flex; width: 28px; height: 28px; border-radius: 50%; align-items: center; justify-content: center;
  background: #e8f1fb; color: #1f5f99; font-weight: 800; font-size: .9rem; margin-bottom: 8px;}
.step .title {font-weight: 700; color: #0f2742; margin-bottom: 4px;}
.step .text {font-size: .88rem; color: #5b6676; line-height: 1.5;}

.footer {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #e6eaf0; color: #7a8594; font-size: .82rem;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;}

#MainMenu, footer, [data-testid="stStatusWidget"] {visibility: hidden;}
</style>
"""


def page(title: str, subtitle: str = "", show_title: bool = True) -> None:
    st.set_page_config(page_title=f"{title} | {branding.APP_NAME}", page_icon="🧪", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    # Dataset / experiment selectors go above the branding block.
    st.session_state["_sidebar_controls"] = st.sidebar.container()
    st.sidebar.markdown(
        f"<div class='side-card'><div class='label'>Developed by</div>"
        f"<div class='name'><a href='{branding.AUTHOR_URL}' target='_blank' rel='noopener'>{branding.AUTHOR}</a></div>"
        f"{branding.PROGRAM} · {branding.SCHOOL}<br>{branding.UNIVERSITY}<br>"
        f"Academic year {branding.ACADEMIC_YEAR}<br>"
        f"<span class='small-note'>Open source · {branding.LICENSE} License</span></div>",
        unsafe_allow_html=True)
    professors = "".join(f"<li><a href='{url}' target='_blank' rel='noopener'>{html.escape(name)}</a></li>"
                         for name, url in branding.PROFESSORS)
    st.sidebar.markdown(f"<div class='side-card'><div class='label'>Professors</div><ul>{professors}</ul></div>",
                        unsafe_allow_html=True)
    if branding.UNIVERSITY_LOGO.exists():
        st.sidebar.markdown("<div class='side-logo'></div>", unsafe_allow_html=True)
        st.sidebar.image(str(branding.UNIVERSITY_LOGO), width="stretch")
    if show_title:
        st.title(title)
        if subtitle:
            st.caption(subtitle)


def footer() -> None:
    st.markdown(
        f"<div class='footer'><span>{branding.APP_NAME} · open-source project ({branding.LICENSE} License) · "
        f"© {branding.YEAR} {branding.AUTHOR}</span>"
        f"<span>{branding.PROGRAM} · {branding.SCHOOL} · {branding.UNIVERSITY} · {branding.ACADEMIC_YEAR}</span></div>",
        unsafe_allow_html=True)


def call(fn, *args, **kwargs):
    """Run an API call; show the error and stop the page if it fails."""
    try:
        return fn(*args, **kwargs)
    except api.ApiError as exc:
        st.error(exc.message)
        st.stop()


def try_call(fn, *args, **kwargs):
    """Run an API call; return ``(result, error_message)`` without stopping the page."""
    try:
        return fn(*args, **kwargs), None
    except api.ApiError as exc:
        return None, exc.message


def _controls():
    return st.session_state.get("_sidebar_controls") or st.sidebar


def select_dataset(required: bool = True) -> dict | None:
    datasets = call(api.get, "/api/datasets")
    if not datasets:
        if required:
            st.info("No dataset yet. Upload one in **Dataset Manager** first.")
            st.stop()
        return None
    ids = [d["id"] for d in datasets]
    current = st.session_state.get("dataset_id")
    index = ids.index(current) if current in ids else 0
    labels = {d["id"]: f"{d['name']}  ({d['n_rows']:,} × {d['n_columns']})" for d in datasets}
    chosen = _controls().selectbox("Dataset", ids, index=index, format_func=labels.get, key="dataset_select")
    st.session_state["dataset_id"] = chosen
    return next(d for d in datasets if d["id"] == chosen)


def select_experiment(dataset_id: str, completed_only: bool = True) -> dict | None:
    experiments = call(api.get, f"/api/datasets/{dataset_id}/experiments")
    if completed_only:
        experiments = [e for e in experiments if e["status"] == "completed"]
    if not experiments:
        st.info("No completed experiment for this dataset. Start one in **AutoML Training**.")
        st.stop()
    ids = [e["id"] for e in experiments]
    current = st.session_state.get("experiment_id")
    index = ids.index(current) if current in ids else 0
    labels = {e["id"]: f"{(e['created_at'] or '')[:19].replace('T', ' ')} · target {e['config'].get('target')} · {e['status']}"
              for e in experiments}
    chosen = _controls().selectbox("Experiment", ids, index=index, format_func=labels.get, key="experiment_select")
    st.session_state["experiment_id"] = chosen
    return next(e for e in experiments if e["id"] == chosen)


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "n/a"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} GB"


def fmt(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def bullet_list(items: list[str]) -> None:
    if items:
        st.markdown("\n".join(f"- {item}" for item in items))
