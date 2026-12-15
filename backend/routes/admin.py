# backend/routes/admin.py - session administration and trace inspection
"""
Every /admin endpoint needs the header  X-Admin-Key: <ADMIN_API_KEY>.
If ADMIN_API_KEY is not set the admin API is switched off (503), so it is
never open by accident. The key is compared in constant time.
"""
import hmac
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from backend.agents import agent_of_document
from backend.routes.upload import DOCUMENTS_DIR, documents_metadata


def require_admin(x_admin_key: str = Header(default="")):
    expected = os.getenv("ADMIN_API_KEY", "")
    if not expected:
        raise HTTPException(503, "Admin API disabled: set ADMIN_API_KEY on the backend")
    if not hmac.compare_digest(x_admin_key.encode(), expected.encode()):
        raise HTTPException(401, "Wrong or missing X-Admin-Key")


router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/stats")
def stats(request: Request):
    return {**request.app.state.store.stats(), "documents": len(documents_metadata),
            "agents": list(request.app.state.agents)}


@router.get("/sessions")
def list_sessions(request: Request, limit: int = 50, offset: int = 0, search: str = ""):
    return request.app.state.store.list_sessions(min(limit, 500), max(offset, 0), search)


@router.get("/sessions/{session_id}")
def get_session(request: Request, session_id: str):
    store = request.app.state.store
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    session["traces"] = store.list_traces(limit=500, session_id=session_id)
    return session


@router.get("/sessions/{session_id}/export")
def export_session(request: Request, session_id: str):
    """The whole session with every trace and span, as a JSON download."""
    store = request.app.state.store
    session = store.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    session["traces"] = [store.get_trace(t["id"]) for t in store.list_traces(limit=500, session_id=session_id)]
    return Response(json.dumps(session, indent=2, ensure_ascii=False, default=str), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="session-{session_id}.json"'})


@router.delete("/sessions/{session_id}")
def delete_session(request: Request, session_id: str):
    if not request.app.state.store.delete_session(session_id):
        raise HTTPException(404, "Session not found")
    return {"deleted": session_id}


@router.get("/traces")
def list_traces(request: Request, limit: int = 50, offset: int = 0, status: str | None = None):
    return request.app.state.store.list_traces(min(limit, 500), max(offset, 0), status=status)


@router.get("/traces/{trace_id}")
def get_trace(request: Request, trace_id: str):
    trace = request.app.state.store.get_trace(trace_id)
    if not trace:
        raise HTTPException(404, "Trace not found")
    return trace


@router.get("/documents")
def documents(request: Request):
    """Every document with the agent that owns it."""
    agents = request.app.state.agents
    return [{"document_id": d, "filename": m.get("filename"), "total_chunks": m.get("total_chunks"),
             "agent": agent_of_document(m, agents), "assigned": bool(m.get("agent"))}
            for d, m in documents_metadata.items()]


class AgentAssignment(BaseModel):
    agent: str | None = None   # None or "" = back to filename rules


@router.put("/documents/{document_id}/agent")
def assign_agent(request: Request, document_id: str, body: AgentAssignment):
    meta = documents_metadata.get(document_id)
    if not meta:
        raise HTTPException(404, "Document not found")
    if body.agent and body.agent not in request.app.state.agents:
        raise HTTPException(400, f"Unknown agent '{body.agent}'")
    if body.agent:
        meta["agent"] = body.agent
    else:
        meta.pop("agent", None)
    meta_file = Path(DOCUMENTS_DIR) / document_id / "meta.json"
    if meta_file.exists():
        meta_file.write_text(json.dumps(meta, indent=2))
    return {"document_id": document_id, "agent": agent_of_document(meta, request.app.state.agents)}


# ============================================================
# EVALUATION (RAGAS, run from the admin page)
# ============================================================
# The eval harness is a separate script because it needs the RAGAS judge
# dependencies and must not block the API. It is started as a child process;
# its output is captured live so the admin page can show progress and scores.
REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_ragas.py"
EVAL_RESULTS = REPO_ROOT / "eval_results.json"

EVAL_METRICS = {"faithfulness", "answer_relevancy", "context_precision", "context_recall", "factual_correctness"}
EVAL_LOG_LIMIT = 400


def _load_saved_results() -> dict | None:
    """The last run's scores, so the admin page still shows them after a restart."""
    try:
        return json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_eval = {
    "status": "idle",          # idle | running | done | error
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "backend": None,
    "model": None,
    "metrics": [],
    "progress": {"done": 0, "total": None},
    "lines": [],
    "error": None,
    "results": _load_saved_results(),   # last run from disk, replaced by a new run
    "stopped": False,
    "process": None,           # the running Popen, never serialized
}
_eval_lock = threading.Lock()


def _eval_snapshot() -> dict:
    with _eval_lock:
        state = {k: v for k, v in _eval.items() if k != "process"}
        state["lines"] = list(_eval["lines"])
        if _eval["started_at"]:
            end = _eval["finished_at"] or time.time()
            state["elapsed_s"] = round(end - _eval["started_at"], 1)
        else:
            state["elapsed_s"] = None
    return state


DEFAULT_EVAL_MODEL = "gemini-flash-lite-latest"
# Always offered in the admin dropdown, even if the live model list omits them.
EVAL_MODEL_ALIASES = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-pro-latest"]
# Non-chat Gemini models (images, speech, embeddings, ...) that the judge cannot use.
_EVAL_MODEL_EXCLUDE = ("tts", "image", "embedding", "embed", "robotics", "computer-use",
                       "transcribe", "audio", "live", "nano-banana", "antigravity",
                       "deep-research", "customtools", "lyria")
_eval_models_cache = {"at": 0.0, "models": None}


def _is_chat_model(name: str) -> bool:
    return name.startswith("gemini-") and not any(tag in name for tag in _EVAL_MODEL_EXCLUDE)


def _list_gemini_models() -> list[str]:
    """Chat-capable Gemini model ids for the judge; aliases only if the API fails."""
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        return list(EVAL_MODEL_ALIASES)
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         headers={"x-goog-api-key": key}, timeout=10)
        r.raise_for_status()
        names = [m["name"].removeprefix("models/") for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
    except Exception:
        return list(EVAL_MODEL_ALIASES)
    rest = sorted({n for n in names if _is_chat_model(n)} - set(EVAL_MODEL_ALIASES))
    return [*EVAL_MODEL_ALIASES, *rest]


@router.get("/eval/models")
def eval_models():
    """Judge models for the admin dropdown (cached for an hour)."""
    now = time.time()
    with _eval_lock:
        cached = _eval_models_cache["models"]
        if cached and now - _eval_models_cache["at"] < 3600:
            return {"models": cached, "default": DEFAULT_EVAL_MODEL}
    models = _list_gemini_models()
    with _eval_lock:
        _eval_models_cache.update(at=now, models=models)
    return {"models": models, "default": DEFAULT_EVAL_MODEL}


class EvalRequest(BaseModel):
    backend: str = ""                                   # e.g. http://127.0.0.1:8010/api
    model: str = DEFAULT_EVAL_MODEL                     # RAGAS judge
    metrics: list[str] = sorted(EVAL_METRICS)
    k: int = 5                                          # chunks per question


def _run_eval(proc: subprocess.Popen) -> None:
    """Drain the eval output into the shared state, then load its results file."""
    import re

    try:
        for line in proc.stdout:
            line = line.rstrip()
            with _eval_lock:
                _eval["lines"].append(line)
                del _eval["lines"][:-EVAL_LOG_LIMIT]
                m = re.match(r"\[(\d+)/(\d+)\]", line)
                if m:
                    _eval["progress"] = {"done": int(m.group(1)), "total": int(m.group(2))}

        code = proc.wait()
        with _eval_lock:
            _eval["returncode"] = code
            _eval["finished_at"] = time.time()
            stopped = _eval["stopped"]

        if stopped:
            status, error, results = "error", "stopped by admin", None
        elif code == 0:
            results = json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
            status, error = "done", None
        else:
            status, error, results = "error", f"evaluation exited with code {code}", None

        with _eval_lock:
            _eval.update(status=status, error=error, results=results)
    except Exception as exc:                       # a broken run must not kill the API
        with _eval_lock:
            _eval.update(status="error", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
    finally:
        with _eval_lock:
            _eval["process"] = None


@router.post("/eval/run")
def start_eval(req: EvalRequest):
    if req.backend and not req.backend.startswith(("http://", "https://")):
        raise HTTPException(400, "backend must be an http(s) URL")
    if not req.model.strip():
        raise HTTPException(400, "Judge model must not be empty")
    unknown = set(req.metrics) - EVAL_METRICS
    if unknown:
        raise HTTPException(400, f"Unknown metrics: {', '.join(sorted(unknown))}")
    if not req.metrics:
        raise HTTPException(400, "Pick at least one metric")

    with _eval_lock:
        if _eval["status"] == "running":
            raise HTTPException(409, "An evaluation is already running")
        _eval.update(status="running", started_at=time.time(), finished_at=None, returncode=None,
                     backend=req.backend or None, model=req.model, metrics=list(req.metrics),
                     progress={"done": 0, "total": None}, lines=[], error=None, results=None,
                     stopped=False)

    argv = [sys.executable, "-u", str(EVAL_SCRIPT),
            "--model", req.model, "--metrics", ",".join(req.metrics),
            "--k", str(max(1, min(req.k, 10))), "--out", str(EVAL_RESULTS)]
    if req.backend:
        argv += ["--backend", req.backend]
    try:
        proc = subprocess.Popen(argv, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except Exception as exc:
        with _eval_lock:
            _eval.update(status="error", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        raise HTTPException(500, f"Could not start the evaluation: {exc}")
    with _eval_lock:
        _eval["process"] = proc
    threading.Thread(target=_run_eval, args=(proc,), daemon=True).start()
    return _eval_snapshot()


@router.post("/eval/stop")
def stop_eval():
    with _eval_lock:
        proc = _eval["process"]
        if _eval["status"] != "running" or proc is None:
            raise HTTPException(409, "No evaluation is running")
        _eval["stopped"] = True
    proc.terminate()
    return {"status": "stopping"}


@router.get("/eval/status")
def eval_status():
    """Current or last evaluation: status, progress, log tail and scores."""
    return _eval_snapshot()
