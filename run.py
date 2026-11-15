"""Start the whole platform with one command:  python run.py

* finds a free port for the API (8000, 8001, ...) and for the web interface (8501, 8502, ...)
* starts the FastAPI backend and waits until it answers
* starts Streamlit pointed at that backend and opens the browser
* Ctrl+C stops both
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def free_port(start: int, attempts: int = 20) -> int:
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, port)) != 0:  # nothing listening
                try:
                    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s2.bind((HOST, port))
                    s2.close()
                    return port
                except OSError:
                    continue
    raise SystemExit(f"No free port found between {start} and {start + attempts - 1}.")


def wait_for(url: str, process: subprocess.Popen, timeout: float = 60) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> None:
    os.chdir(ROOT)
    api_port, ui_port = free_port(8000), free_port(8501)
    api_url, ui_url = f"http://{HOST}:{api_port}", f"http://localhost:{ui_port}"
    env = {**os.environ, "AUTOML_API_URL": api_url, "AUTOML_PUBLIC_API_URL": f"http://localhost:{api_port}"}

    print(f"Starting API on {api_url} ...")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", HOST,
                            "--port", str(api_port)], env=env)
    if not wait_for(f"{api_url}/api/health", api):
        api.terminate()
        raise SystemExit("The API did not start. Read the error printed above.")

    print(f"Starting web interface on {ui_url} ...")
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "frontend/app.py", "--server.port", str(ui_port),
                           "--server.address", "localhost"], env=env)
    if wait_for(f"http://localhost:{ui_port}/_stcore/health", ui):
        webbrowser.open(ui_url)

    print("\n" + "=" * 60)
    print(f"  Web interface : {ui_url}")
    print(f"  API docs      : http://localhost:{api_port}/docs")
    print("  Press Ctrl+C to stop both.")
    print("=" * 60 + "\n")
    try:
        while api.poll() is None and ui.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for process in (ui, api):
            if process.poll() is None:
                process.terminate()
        for process in (ui, api):
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        print("Stopped.")


if __name__ == "__main__":
    main()
