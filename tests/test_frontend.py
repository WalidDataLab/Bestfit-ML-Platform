"""Smoke tests of the Streamlit pages. HTTP calls are routed to the in-process FastAPI test client."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


@pytest.fixture()
def run_page(client, monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(FRONTEND))
    from components import api

    def fake_send(method, path, timeout, **kwargs):
        return client.request(method, path, **kwargs)

    monkeypatch.setattr(api, "_send", fake_send)
    import streamlit as st
    st.cache_data.clear()

    def _run(script: str, state: dict | None = None) -> AppTest:
        app = AppTest.from_file(str(FRONTEND / script), default_timeout=120)
        for key, value in (state or {}).items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, [e.value for e in app.exception]
        return app

    yield _run
    for name in [m for m in sys.modules if m == "components" or m.startswith("components.")]:
        sys.modules.pop(name)


def _state(experiment: dict) -> dict:
    return {"dataset_id": experiment["dataset"]["id"], "experiment_id": experiment["results"]["experiment_id"]}


def test_home_and_static_pages(run_page, cls_experiment):
    home = run_page("home.py")
    assert [m.label for m in home.metric][:2] == ["Datasets", "Experiments"] and int(home.metric[0].value) >= 1
    assert not run_page("pages/8_API_Documentation.py").error


@pytest.mark.parametrize("fixture_name", ["cls_experiment", "reg_experiment"])
def test_analysis_pages_render_for_both_tasks(run_page, request, fixture_name):
    experiment = request.getfixturevalue(fixture_name)
    for script in ("pages/1_Dataset_Manager.py", "pages/2_Data_Analysis.py", "pages/4_Model_Benchmark.py",
                   "pages/5_Model_Explainability.py", "pages/6_Model_Registry.py"):
        page = run_page(script, _state(experiment))
        assert not page.error, (script, [e.value for e in page.error])


def test_benchmark_rerank_preview(run_page, cls_experiment):
    page = run_page("pages/4_Model_Benchmark.py", _state(cls_experiment))
    next(b for b in page.button if b.label == "Preview ranking").click().run()
    assert not page.exception and not page.error
    assert any("preview" in i.value.lower() for i in page.info)


def test_training_page_starts_an_experiment(run_page, cls_experiment):
    page = run_page("pages/3_AutoML_Training.py", _state(cls_experiment))
    page.multiselect[0].set_value(["decision_tree"])
    next(b for b in page.button if b.label == "Start training").click().run()
    assert not page.exception and not page.error, [e.value for e in page.error]
    assert any("Experiment finished" in s.value for s in page.success)


def test_prediction_studio_single_prediction(run_page, cls_experiment, client):
    client.post(f"/api/models/{cls_experiment['model']['id']}/activate")
    page = run_page("pages/7_Prediction_Studio.py", _state(cls_experiment))
    next(b for b in page.button if b.label == "Predict").click().run()
    assert not page.exception and not page.error, [e.value for e in page.error]
    assert any(m.label == "Predicted class" and m.value in {"yes", "no"} for m in page.metric)


def test_navigation_entry_point(run_page, cls_experiment):
    app = run_page("app.py")
    assert not app.error and any(m.label == "Datasets" for m in app.metric)
