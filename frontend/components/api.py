"""REST client used by every Streamlit page. The frontend never imports the engine.

Speed notes
* One persistent HTTP client (keep-alive) is reused for every call instead of opening a new
  connection per request.
* The default URL uses 127.0.0.1, not "localhost": on Windows, "localhost" is tried over IPv6
  first and can add a delay of up to ~2 seconds to every request.
* Read-only data that never changes (algorithm catalogue, results of a finished experiment) is
  cached; every write through this module clears the cache.
"""
from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("AUTOML_API_URL", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_API_URL = os.getenv("AUTOML_PUBLIC_API_URL", API_URL.replace("127.0.0.1", "localhost")).rstrip("/")
_HEADERS = {"X-API-Key": os.environ["AUTOML_API_KEY"]} if os.getenv("AUTOML_API_KEY") else {}


class ApiError(Exception):
    def __init__(self, status_code: int, detail: Any):
        self.status_code, self.detail = status_code, detail
        super().__init__(self.message)

    @property
    def message(self) -> str:
        d = self.detail
        if isinstance(d, dict):
            parts = [str(d.get("message", ""))] + [str(e) for e in d.get("errors", [])]
            if d.get("missing"):
                parts.append(f"missing: {d['missing']}")
            return " ".join(p for p in parts if p) or str(d)
        if isinstance(d, list):  # FastAPI validation errors
            return "; ".join(f"{'.'.join(str(x) for x in e.get('loc', [])[1:])}: {e.get('msg')}" if isinstance(e, dict)
                             else str(e) for e in d)
        return str(d)


@st.cache_resource(show_spinner=False)
def _client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, headers=_HEADERS, timeout=httpx.Timeout(120.0, connect=5.0),
                        limits=httpx.Limits(max_keepalive_connections=10, max_connections=20))


def _send(method: str, path: str, timeout: float, **kwargs) -> httpx.Response:
    """Single point where HTTP happens (patched by the tests)."""
    return _client().request(method, path, timeout=timeout, **kwargs)


def _request(method: str, path: str, timeout: float = 120.0, raw: bool = False, **kwargs):
    try:
        response = _send(method, path, timeout, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(0, f"Cannot reach the backend at {API_URL} ({type(exc).__name__}). Is the API running?") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(response.status_code, detail)
    if raw:
        return response
    return response.json() if "application/json" in response.headers.get("content-type", "") else response.text


def _changed() -> None:
    """Any write may change what cached reads return."""
    st.cache_data.clear()


def get(path: str, **params):
    return _request("GET", path, params={k: v for k, v in params.items() if v is not None})


@st.cache_data(ttl=3600, show_spinner=False)
def get_static(path: str):
    """Cached GET for data that does not change while the server runs (e.g. /api/algorithms)."""
    return get(path)


@st.cache_data(ttl=600, show_spinner=False, max_entries=20)
def get_results(experiment_id: str, include_details: bool = True):
    """Results of a completed experiment (immutable except through a re-rank, which clears the cache)."""
    return get(f"/api/experiments/{experiment_id}/results", include_details=include_details)


def post(path: str, json: dict | None = None, timeout: float = 600.0, **params):
    result = _request("POST", path, json=json if json is not None else {}, timeout=timeout,
                      params={k: v for k, v in params.items() if v is not None})
    _changed()
    return result


def patch(path: str, json: dict):
    result = _request("PATCH", path, json=json)
    _changed()
    return result


def delete(path: str, **params):
    result = _request("DELETE", path, params=params)
    _changed()
    return result


def upload(path: str, filename: str, content: bytes, data: dict | None = None, raw: bool = False, **params):
    result = _request("POST", path, files={"file": (filename, content)}, data=data or {}, params=params,
                      timeout=600.0, raw=raw)
    _changed()
    return result
