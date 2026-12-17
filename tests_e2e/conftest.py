# tests_e2e/conftest.py - start the real dev server (web UI + API) for Playwright E2E tests.
# The suite runs without an LLM key: it only exercises modes that need no model
# (library answers, calculator tool, auth, upload/ingestion, admin, share links).
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

REPO = Path(__file__).resolve().parents[1]
PORT = int(os.getenv("E2E_PORT", "8011"))


@pytest.fixture(scope="session")
def base_url(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("e2e_app")
    env = {**os.environ,
           "PYTHONPATH": str(REPO), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "RAG_DB_PATH": str(workdir / "rag.db"),
           "ADMIN_API_KEY": "e2e-admin-key",
           # No external calls / LLM from the E2E server; calculator stays on.
           "WEB_SEARCH_ENABLED": "false", "WEB_FETCH_PAGES": "false", "TOOLS_ENABLED": "true",
           "CONNECTOR_POLL_SECONDS": "3600",
           "RATE_LIMIT_CHAT": "0", "RATE_LIMIT_UPLOAD": "0", "RATE_LIMIT_AUTH": "0"}
    # Never let a developer .env inject real keys into the E2E server.
    for key in ("GEMINI_API_KEY", "TAVILY_API_KEY", "BRAVE_SEARCH_API_KEY", "SENTRY_DSN"):
        env.pop(key, None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "scripts.dev_server:app", "--port", str(PORT),
         "--log-level", "warning"],
        cwd=str(workdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{PORT}"
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"E2E server exited early:\n{out[-4000:]}")
        try:
            if requests.get(url + "/api/health", timeout=2).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        proc.terminate()
        raise RuntimeError("E2E server did not start within 180s")
    yield url
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
