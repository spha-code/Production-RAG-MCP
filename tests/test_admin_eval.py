# tests/test_admin_eval.py - the admin evaluation endpoints (subprocess mocked)
import json
from unittest.mock import MagicMock, patch

import pytest

from backend.routes import admin

ADMIN = {"X-Admin-Key": "test-admin-key"}


@pytest.fixture(autouse=True)
def clean_eval():
    """Each test starts from an idle evaluator."""
    def reset():
        admin._eval.update(status="idle", started_at=None, finished_at=None, returncode=None,
                           backend=None, model=None, metrics=[], progress={"done": 0, "total": None},
                           lines=[], error=None, results=None, stopped=False, process=None)
    reset()
    yield
    reset()


@pytest.fixture
def admin_key(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")


def start(client, **body):
    payload = {"backend": "http://127.0.0.1:8010/api", **body}
    with patch.object(admin.subprocess, "Popen", return_value=MagicMock()) as popen, \
         patch.object(admin, "_run_eval"):
        response = client.post("/admin/eval/run", json=payload, headers=ADMIN)
    return response, popen


def test_eval_endpoints_need_the_admin_key(anon_client, admin_key):
    assert anon_client.get("/admin/eval/status").status_code == 401
    assert anon_client.get("/admin/eval/status", headers={"X-Admin-Key": "wrong"}).status_code == 401


def test_status_starts_idle(client, admin_key):
    data = client.get("/admin/eval/status", headers=ADMIN).json()
    assert data["status"] == "idle"
    assert "process" not in data


def test_run_starts_the_harness_with_the_requested_options(client, admin_key):
    response, popen = start(client, model="judge-x", metrics=["faithfulness"], k=2)

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    argv = popen.call_args.args[0]
    assert "eval_ragas.py" in " ".join(argv)
    assert "--model" in argv and "judge-x" in argv
    assert "--metrics" in argv and "faithfulness" in argv
    assert "--backend" in argv and "http://127.0.0.1:8010/api" in argv
    assert "--out" in argv
    assert popen.call_args.kwargs["cwd"] == admin.REPO_ROOT


def test_a_second_run_is_rejected_while_one_is_running(client, admin_key):
    admin._eval["status"] = "running"
    response = client.post("/admin/eval/run", json={"backend": "http://127.0.0.1:8010/api"},
                           headers=ADMIN)
    assert response.status_code == 409


def test_invalid_backend_and_unknown_metrics_are_rejected(client, admin_key):
    bad_backend = client.post("/admin/eval/run", json={"backend": "file:///etc/passwd"}, headers=ADMIN)
    bad_metric = client.post("/admin/eval/run", json={"metrics": ["vibes"]}, headers=ADMIN)
    assert bad_backend.status_code == 400
    assert bad_metric.status_code == 400


def test_stop_needs_a_running_evaluation(client, admin_key):
    assert client.post("/admin/eval/stop", headers=ADMIN).status_code == 409

    proc = MagicMock()
    admin._eval.update(status="running", process=proc)
    assert client.post("/admin/eval/stop", headers=ADMIN).status_code == 200
    proc.terminate.assert_called_once()
    assert admin._eval["stopped"] is True


def test_status_never_leaks_the_process_handle(client, admin_key):
    admin._eval.update(status="running", process=object(), started_at=1.0)
    data = client.get("/admin/eval/status", headers=ADMIN).json()
    assert "process" not in data
    assert data["elapsed_s"] is not None


def test_the_last_saved_run_is_loaded_from_disk(tmp_path, monkeypatch):
    path = tmp_path / "eval_results.json"
    path.write_text(json.dumps({"judge_model": "m", "averages": {"faithfulness": 0.5}, "results": []}),
                    encoding="utf-8")
    monkeypatch.setattr(admin, "EVAL_RESULTS", path)
    assert admin._load_saved_results()["averages"]["faithfulness"] == 0.5


def test_a_broken_saved_run_is_ignored(tmp_path, monkeypatch):
    path = tmp_path / "eval_results.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(admin, "EVAL_RESULTS", path)
    assert admin._load_saved_results() is None


def test_eval_models_lists_gemini_chat_models(client, admin_key, monkeypatch):
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {"models": [
                {"name": "models/gemini-3.1-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash-tts", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemma-4-31b-it", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
            ]}

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(admin.requests, "get", lambda *a, **k: Response())
    monkeypatch.setitem(admin._eval_models_cache, "at", 0.0)
    monkeypatch.setitem(admin._eval_models_cache, "models", None)

    data = client.get("/admin/eval/models", headers=ADMIN).json()
    assert data["models"] == ["gemini-flash-lite-latest", "gemini-flash-latest",
                              "gemini-pro-latest", "gemini-3.1-flash-lite"]
    assert data["default"] == "gemini-flash-lite-latest"


def test_eval_models_needs_the_admin_key_and_falls_back(anon_client, admin_key, monkeypatch):
    assert anon_client.get("/admin/eval/models").status_code == 401

    def boom(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(admin.requests, "get", boom)
    monkeypatch.setitem(admin._eval_models_cache, "at", 0.0)
    monkeypatch.setitem(admin._eval_models_cache, "models", None)
    data = anon_client.get("/admin/eval/models", headers=ADMIN).json()
    assert data["models"][0] == "gemini-flash-lite-latest"
