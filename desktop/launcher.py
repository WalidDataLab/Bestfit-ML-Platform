"""BestFit ML Platform - desktop launcher.

Starts the API and the web interface on free local ports, opens the browser and shows a small
control window ("Open", "Data folder", "Quit"). Used both from source (python desktop/launcher.py)
and as the entry point of the packaged Windows application.

Modes
    (no argument)      normal start with control window
    --ui PORT API_URL  internal: run the Streamlit server (started as a child process)
    --selftest         start everything, run a small end-to-end check, exit 0 / 1 (used by CI)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "BestFit ML Platform"
FROZEN = getattr(sys, "frozen", False)
RESOURCES = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    path = Path(base) / "BestFitML"
    path.mkdir(parents=True, exist_ok=True)
    return path


def redirect_output(name: str) -> None:
    """A windowed executable has no console; keep a log file instead (needed by uvicorn logging)."""
    if FROZEN or sys.stdout is None:
        log = open(data_dir() / f"{name}.log", "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stderr = log


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get(url: str, timeout: float = 3.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def wait_until_up(url: str, timeout: float, process: subprocess.Popen | None = None) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            return False
        try:
            http_get(url)
            return True
        except OSError:
            time.sleep(0.4)
    return False


# --------------------------------------------------------------------------- #
# Web interface (child process)
# --------------------------------------------------------------------------- #
def run_ui(port: int, api_url: str) -> None:
    redirect_output("ui")
    os.environ["AUTOML_API_URL"] = api_url
    os.environ["AUTOML_PUBLIC_API_URL"] = api_url.replace("127.0.0.1", "localhost")
    os.chdir(RESOURCES)  # picks up .streamlit/config.toml (theme)
    from streamlit.web import bootstrap

    flags = {
        "server.port": port, "server.address": "127.0.0.1", "server.headless": True,
        "server.fileWatcherType": "none", "server.runOnSave": False, "global.developmentMode": False,
        "browser.gatherUsageStats": False, "client.toolbarMode": "minimal",
    }
    bootstrap.load_config_options(flag_options=flags)
    bootstrap.run(str(RESOURCES / "frontend" / "app.py"), False, [], flags)


def check_frontend_imports() -> None:
    """Import what the Streamlit pages need (they are data files, so the bundler cannot see them)."""
    sys.path.insert(0, str(RESOURCES / "frontend"))
    import httpx  # noqa: F401
    import pandas  # noqa: F401
    import plotly.express  # noqa: F401
    import plotly.graph_objects  # noqa: F401
    import streamlit  # noqa: F401
    from components import api, branding, charts, ui  # noqa: F401
    assert branding.UNIVERSITY_LOGO.exists(), "logo missing from the bundle"


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class Platform:
    def __init__(self) -> None:
        self.storage = data_dir() / "storage"
        os.environ.setdefault("AUTOML_STORAGE_DIR", str(self.storage))
        self.api_port, self.ui_port = free_port(), free_port()
        self.api_url = f"http://127.0.0.1:{self.api_port}"
        self.ui_url = f"http://localhost:{self.ui_port}"
        self.server = None
        self.ui_process: subprocess.Popen | None = None

    def start_api(self) -> None:
        import uvicorn

        from backend.app.main import app
        config = uvicorn.Config(app, host="127.0.0.1", port=self.api_port, log_level="warning", log_config=None)
        self.server = uvicorn.Server(config)
        threading.Thread(target=self.server.run, daemon=True, name="api").start()
        if not wait_until_up(f"{self.api_url}/api/health", 90):
            raise RuntimeError("The analysis engine (API) did not start.")

    def start_ui(self) -> None:
        cmd = [sys.executable] if FROZEN else [sys.executable, str(Path(__file__).resolve())]
        cmd += ["--ui", str(self.ui_port), self.api_url]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.ui_process = subprocess.Popen(cmd, creationflags=flags, env=os.environ.copy())
        if not wait_until_up(f"http://127.0.0.1:{self.ui_port}/_stcore/health", 120, self.ui_process):
            raise RuntimeError("The web interface did not start.")

    def start(self) -> None:
        self.start_api()
        self.start_ui()

    def stop(self) -> None:
        if self.ui_process and self.ui_process.poll() is None:
            self.ui_process.terminate()
            try:
                self.ui_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.ui_process.kill()
        if self.server is not None:
            self.server.should_exit = True

    def open_browser(self) -> None:
        webbrowser.open(self.ui_url)

    def open_data_folder(self) -> None:
        if sys.platform.startswith("win"):
            os.startfile(self.storage)  # noqa: S606
        else:
            webbrowser.open(self.storage.as_uri())


def selftest() -> int:
    """End-to-end check of a packaged build: servers, frontend imports, one small training run."""
    redirect_output("selftest")
    platform = Platform()
    try:
        check_frontend_imports()
        print("frontend imports: ok")
        platform.start()
        print("api + ui started")
        base = platform.api_url
        csv = (RESOURCES / "examples" / "housing_rent_synthetic.csv").read_bytes()
        boundary = "----bestfit"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"rent.csv\"\r\n"
                "Content-Type: text/csv\r\n\r\n").encode() + csv + f"\r\n--{boundary}--\r\n".encode()

        def call(method, path, payload=None, raw=None, content_type="application/json"):
            data = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
            req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": content_type})
            with urllib.request.urlopen(req, timeout=300) as response:
                return json.loads(response.read())

        dataset = call("POST", "/api/datasets/upload", raw=body, content_type=f"multipart/form-data; boundary={boundary}")
        experiment = call("POST", f"/api/datasets/{dataset['id']}/train",
                          {"target": "monthly_rent_eur", "algorithms": ["ridge", "random_forest"], "cv_folds": 3})
        for _ in range(300):
            status = call("GET", f"/api/experiments/{experiment['id']}")
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(1)
        assert status["status"] == "completed", status
        model = call("POST", f"/api/experiments/{experiment['id']}/select-model", {})["model"]
        record = {f["name"]: (f.get("median") if f["kind"] == "numeric" else f.get("most_frequent"))
                  for f in model["feature_schema"]}
        prediction = call("POST", f"/api/models/{model['id']}/predict", {"record": record})
        print("training + prediction: ok", prediction["predictions"][0])
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        platform.stop()


def run_app() -> None:
    redirect_output("app")
    platform = Platform()
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError:  # no GUI toolkit: run headless until Ctrl+C
        platform.start()
        platform.open_browser()
        print(f"{APP_NAME} running at {platform.ui_url} - press Ctrl+C to stop")
        try:
            while platform.ui_process and platform.ui_process.poll() is None:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        platform.stop()
        return

    root = tk.Tk()
    root.title(APP_NAME)
    root.geometry("420x210")
    root.resizable(False, False)
    icon = RESOURCES / "packaging" / "icon.ico"
    if icon.exists() and sys.platform.startswith("win"):
        root.iconbitmap(str(icon))
    tk.Label(root, text=APP_NAME, font=("Segoe UI", 15, "bold"), fg="#0f2742").pack(pady=(16, 2))
    status = tk.StringVar(value="Starting... this can take up to a minute the first time.")
    tk.Label(root, textvariable=status, font=("Segoe UI", 9), fg="#4a5565", wraplength=380).pack(pady=(0, 12))
    buttons = tk.Frame(root)
    buttons.pack()
    open_btn = tk.Button(buttons, text="Open in browser", width=15, state="disabled", command=platform.open_browser)
    data_btn = tk.Button(buttons, text="Data folder", width=12, command=platform.open_data_folder)
    open_btn.grid(row=0, column=0, padx=4)
    data_btn.grid(row=0, column=1, padx=4)
    tk.Label(root, text="Keep this window open while you use the application.", font=("Segoe UI", 8),
             fg="#7a8594").pack(pady=(14, 0))

    def quit_app() -> None:
        status.set("Stopping...")
        root.update()
        platform.stop()
        root.destroy()

    tk.Button(buttons, text="Quit", width=8, command=quit_app).grid(row=0, column=2, padx=4)
    root.protocol("WM_DELETE_WINDOW", quit_app)

    def boot() -> None:
        try:
            platform.start()
        except Exception as exc:  # shown to the user, details in the log file
            traceback.print_exc()
            root.after(0, lambda: (status.set(f"Could not start: {exc}"),
                                   messagebox.showerror(APP_NAME, f"Could not start.\n\n{exc}\n\nLog: {data_dir()}")))
            return
        root.after(0, lambda: (status.set(f"Running at {platform.ui_url}"), open_btn.config(state="normal")))
        platform.open_browser()

    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--ui":
        run_ui(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    else:
        run_app()


if __name__ == "__main__":
    if not FROZEN:
        sys.path.insert(0, str(RESOURCES))
    main()
