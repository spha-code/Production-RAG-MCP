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
import uuid
from pathlib import Path
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from backend import audit, auth, privacy, storage, usage
from backend.agents import agent_of_document
from backend.routes.upload import DOCUMENTS_DIR, documents_metadata


def require_admin(request: Request, x_admin_key: str = Header(default="")):
    """Platform admin access: a signed-in platform admin OR the legacy ADMIN_API_KEY."""
    expected = os.getenv("ADMIN_API_KEY", "")
    if expected and hmac.compare_digest(x_admin_key.encode(), expected.encode()):
        return {"via": "key"}
    user = auth.user_from_request(request)
    if user:
        if not user["is_platform_admin"]:
            raise HTTPException(403, "Platform admin role required")
        return {"via": "session", "user_id": user["id"]}
    if not expected:
        raise HTTPException(503, "Admin API disabled: set ADMIN_API_KEY on the backend or sign in as a platform admin")
    raise HTTPException(401, "Wrong or missing X-Admin-Key")


router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/stats")
def stats(request: Request):
    store = request.app.state.store
    return {**store.stats(), "documents": len(documents_metadata),
            "agents": list(request.app.state.agents), "users": store.count_users(),
            "workspaces": len(store.list_workspaces()),
            "ingest_queue": store.ingest_queue_counts()}


# ============================================================
# USERS & WORKSPACES (Phase 0: accounts, roles, memberships)
# ============================================================
class AdminUserCreate(BaseModel):
    email: str
    password: str
    name: str = ""
    is_platform_admin: bool = False
    workspace_id: str = "default"
    role: str = "viewer"


class AdminUserUpdate(BaseModel):
    name: str | None = None
    disabled: bool | None = None
    is_platform_admin: bool | None = None


class PasswordReset(BaseModel):
    password: str


class WorkspaceCreate(BaseModel):
    name: str


class MemberUpdate(BaseModel):
    role: str


def _user_with_workspaces(store, user: dict) -> dict:
    return {**auth.public_user(user), "workspaces": store.list_user_workspaces(user["id"])}


def _valid_role(role: str) -> str:
    if role not in auth.ROLES:
        raise HTTPException(400, f"Unknown role '{role}'. Valid roles: {', '.join(auth.ROLES)}")
    return role


@router.get("/users")
def list_users(request: Request):
    store = request.app.state.store
    return [_user_with_workspaces(store, u) for u in store.list_users()]


@router.post("/users")
def create_user(request: Request, body: AdminUserCreate):
    store = request.app.state.store
    email = auth.validate_email(body.email)
    password = auth.validate_password(body.password)
    _valid_role(body.role)
    if not store.get_workspace(body.workspace_id):
        raise HTTPException(400, f"Unknown workspace '{body.workspace_id}'")
    if store.get_user_by_email(email):
        raise HTTPException(409, "An account with this email already exists")
    name = (body.name or "").strip()[:80] or email.split("@")[0]
    user = store.create_user(email, name, auth.hash_password(password),
                             is_platform_admin=body.is_platform_admin)
    if not user:
        raise HTTPException(409, "An account with this email already exists")
    store.add_member(body.workspace_id, user["id"], body.role)
    audit.log(store, auth.actor_from_request(request), "user.create", target=user["id"],
              detail={"email": email, "role": body.role, "platform_admin": body.is_platform_admin},
              workspace_id=body.workspace_id)
    return _user_with_workspaces(store, user)


@router.put("/users/{user_id}")
def update_user(user_id: str, body: AdminUserUpdate, request: Request):
    store = request.app.state.store
    target = store.get_user(user_id)
    if not target:
        raise HTTPException(404, "User not found")
    actor = auth.user_from_request(request)
    fields = {}
    if body.name is not None:
        fields["name"] = body.name.strip()[:80]
    if body.disabled is not None:
        if body.disabled and actor and actor["id"] == user_id:
            raise HTTPException(400, "You cannot disable your own account")
        if (body.disabled and target["is_platform_admin"] and not target["disabled"]
                and store.count_platform_admins() <= 1):
            raise HTTPException(400, "At least one enabled platform admin is required")
        fields["disabled"] = int(body.disabled)
    if body.is_platform_admin is not None:
        if not body.is_platform_admin and actor and actor["id"] == user_id:
            raise HTTPException(400, "You cannot remove your own platform-admin role")
        if (not body.is_platform_admin and target["is_platform_admin"] and not target["disabled"]
                and store.count_platform_admins() <= 1):
            raise HTTPException(400, "At least one enabled platform admin is required")
        fields["is_platform_admin"] = int(body.is_platform_admin)
    updated = store.update_user(user_id, **fields) if fields else target
    if fields.get("disabled"):
        store.delete_user_sessions(user_id)       # a disabled user's open sessions stop working
    if fields:
        audit.log(store, auth.actor_from_request(request), "user.update", target=user_id,
                  detail={k: (bool(v) if k in ("disabled", "is_platform_admin") else v)
                          for k, v in fields.items()})
    return _user_with_workspaces(store, updated)


@router.post("/users/{user_id}/password")
def reset_password(user_id: str, body: PasswordReset, request: Request):
    store = request.app.state.store
    if not store.get_user(user_id):
        raise HTTPException(404, "User not found")
    password = auth.validate_password(body.password)
    store.update_user(user_id, password_hash=auth.hash_password(password))
    store.delete_user_sessions(user_id)            # old sessions can no longer use the account
    audit.log(store, auth.actor_from_request(request), "user.password_reset", target=user_id)
    return {"ok": True}


@router.get("/workspaces")
def list_workspaces(request: Request):
    store = request.app.state.store
    out = []
    for workspace in store.list_workspaces():
        members = store.list_members(workspace["id"])
        out.append({**workspace, "members": members, "member_count": len(members)})
    return out


@router.post("/workspaces")
def create_workspace(body: WorkspaceCreate, request: Request):
    store = request.app.state.store
    name = (body.name or "").strip()[:80]
    if not name:
        raise HTTPException(400, "Workspace name must not be empty")
    actor = auth.user_from_request(request)
    workspace = store.create_workspace(name, owner_id=actor["id"] if actor else None)
    audit.log(store, auth.actor_from_request(request), "workspace.create", target=workspace["id"],
              detail={"name": name}, workspace_id=workspace["id"])
    return {**workspace, "members": store.list_members(workspace["id"])}


@router.put("/workspaces/{workspace_id}/members/{user_id}")
def set_workspace_member(workspace_id: str, user_id: str, body: MemberUpdate, request: Request):
    store = request.app.state.store
    if not store.get_workspace(workspace_id):
        raise HTTPException(404, "Workspace not found")
    if not store.get_user(user_id):
        raise HTTPException(404, "User not found")
    role = _valid_role(body.role)
    current = store.get_membership(workspace_id, user_id)
    if current and current["role"] == "owner" and role != "owner" and store.count_workspace_owners(workspace_id) <= 1:
        raise HTTPException(400, "A workspace needs at least one owner")
    store.add_member(workspace_id, user_id, role)
    audit.log(store, auth.actor_from_request(request), "workspace.member_set", target=user_id,
              detail={"role": role}, workspace_id=workspace_id)
    return {"workspace_id": workspace_id, "members": store.list_members(workspace_id)}


@router.delete("/workspaces/{workspace_id}/members/{user_id}")
def remove_workspace_member(workspace_id: str, user_id: str, request: Request):
    store = request.app.state.store
    current = store.get_membership(workspace_id, user_id)
    if not current:
        raise HTTPException(404, "Member not found")
    if current["role"] == "owner" and store.count_workspace_owners(workspace_id) <= 1:
        raise HTTPException(400, "A workspace needs at least one owner")
    store.remove_member(workspace_id, user_id)
    audit.log(store, auth.actor_from_request(request), "workspace.member_remove", target=user_id,
              detail={"role": current["role"]}, workspace_id=workspace_id)
    return {"workspace_id": workspace_id, "members": store.list_members(workspace_id)}


@router.get("/sessions")
def list_sessions(request: Request, limit: int = 50, offset: int = 0, search: str = "",
                  workspace_id: str | None = None):
    return request.app.state.store.list_sessions(min(limit, 500), max(offset, 0), search, workspace_id)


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
    session = request.app.state.store.get_session_owner(session_id)
    if not request.app.state.store.delete_session(session_id):
        raise HTTPException(404, "Session not found")
    audit.log(request.app.state.store, auth.actor_from_request(request), "session.delete",
              target=session_id, workspace_id=(session or {}).get("workspace_id"))
    return {"deleted": session_id}


@router.get("/traces")
def list_traces(request: Request, limit: int = 50, offset: int = 0, status: str | None = None,
                workspace_id: str | None = None):
    return request.app.state.store.list_traces(min(limit, 500), max(offset, 0), status=status,
                                               workspace_id=workspace_id)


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
             "agent": agent_of_document(m, agents), "assigned": bool(m.get("agent")),
             "workspace_id": m.get("workspace_id") or "default",
             "visibility": m.get("visibility") or "workspace"}
            for d, m in documents_metadata.items()]


@router.get("/jobs")
def ingest_jobs(request: Request, status: str | None = None, limit: int = 100):
    """Recent background ingestion jobs across all workspaces (Phase 1)."""
    return request.app.state.store.list_ingest_jobs(status=status, limit=min(max(limit, 1), 500))


# ============================================================
# CONNECTORS (Phase 1 · PR 2): URL crawl connectors with scheduled sync
# ============================================================
def _validate_connector(url: str | None = None, max_pages=None, schedule_minutes=None,
                        visibility=None) -> None:
    if url is not None:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise HTTPException(400, "URL must be an http(s) URL")
        if len(url) > 2000:
            raise HTTPException(400, "URL is too long")
    if max_pages is not None and not (1 <= int(max_pages) <= 100):
        raise HTTPException(400, "max_pages must be between 1 and 100")
    if schedule_minutes is not None and not (0 <= int(schedule_minutes) <= 10080):
        raise HTTPException(400, "schedule_minutes must be between 0 (manual only) and 10080 (7 days)")
    if visibility is not None and visibility not in ("workspace", "private"):
        raise HTTPException(400, "visibility must be 'workspace' or 'private'")


class ConnectorCreate(BaseModel):
    name: str = ""
    url: str
    workspace_id: str = "default"
    max_pages: int = 10
    same_domain: bool = True
    schedule_minutes: int = 0
    visibility: str = "workspace"


class ConnectorUpdate(BaseModel):
    name: str | None = None
    url: str | None = None
    max_pages: int | None = None
    same_domain: bool | None = None
    schedule_minutes: int | None = None
    visibility: str | None = None
    enabled: bool | None = None


def _connector_out(store, connector: dict) -> dict:
    workspace = store.get_workspace(connector["workspace_id"])
    pages = store.list_connector_pages(connector["id"])
    return {**connector, "workspace_name": (workspace or {}).get("name") or connector["workspace_id"],
            "page_count": len(pages)}


@router.get("/connectors")
def list_connectors(request: Request, workspace_id: str | None = None):
    store = request.app.state.store
    return [_connector_out(store, c) for c in store.list_connectors(workspace_id)]


@router.post("/connectors")
def create_connector(body: ConnectorCreate, request: Request):
    store = request.app.state.store
    _validate_connector(body.url, body.max_pages, body.schedule_minutes, body.visibility)
    if not store.get_workspace(body.workspace_id):
        raise HTTPException(400, f"Unknown workspace '{body.workspace_id}'")
    name = (body.name or "").strip()[:80] or urlparse(body.url).netloc
    actor = auth.actor_from_request(request)
    connector = store.create_connector(
        uuid.uuid4().hex, body.workspace_id, actor.get("id") if actor else None, name,
        body.url.strip(), body.max_pages, body.same_domain, body.schedule_minutes, body.visibility)
    audit.log(store, actor, "connector.create", target=connector["id"],
              detail={"url": connector["url"], "schedule_minutes": connector["schedule_minutes"]},
              workspace_id=connector["workspace_id"])
    return _connector_out(store, connector)


@router.put("/connectors/{connector_id}")
def update_connector(connector_id: str, body: ConnectorUpdate, request: Request):
    store = request.app.state.store
    current = store.get_connector(connector_id)
    if not current:
        raise HTTPException(404, "Connector not found")
    _validate_connector(body.url, body.max_pages, body.schedule_minutes, body.visibility)
    fields = {k: getattr(body, k) for k in ("name", "url", "max_pages", "same_domain",
                                             "schedule_minutes", "visibility", "enabled")
              if getattr(body, k) is not None}
    if "name" in fields:
        fields["name"] = fields["name"].strip()[:80] or current["name"]
    if "url" in fields:
        fields["url"] = fields["url"].strip()
    if "url" in fields or "schedule_minutes" in fields:
        fields["next_sync_at"] = None
    updated = store.update_connector(connector_id, **fields)
    audit.log(store, auth.actor_from_request(request), "connector.update", target=connector_id,
              detail={k: v for k, v in fields.items() if k != "next_sync_at"},
              workspace_id=current["workspace_id"])
    if fields.get("enabled"):
        request.app.state.connectors.notify()
    return _connector_out(store, updated)


@router.delete("/connectors/{connector_id}")
def delete_connector(connector_id: str, request: Request):
    store = request.app.state.store
    current = store.get_connector(connector_id)
    if not current:
        raise HTTPException(404, "Connector not found")
    pages = store.list_connector_pages(connector_id)
    store.delete_connector(connector_id)
    # Remove synced documents that no other connector still tracks.
    from backend.routes import upload as upload_routes
    for page in pages:
        doc_id = page.get("document_id")
        if not doc_id:
            continue
        still_used = any(p.get("document_id") == doc_id
                         for other in store.list_connectors()
                         for p in store.list_connector_pages(other["id"]))
        if not still_used:
            upload_routes.remove_document(request.app, doc_id)
    audit.log(store, auth.actor_from_request(request), "connector.delete", target=connector_id,
              detail={"name": current["name"], "url": current["url"]},
              workspace_id=current["workspace_id"])
    return {"deleted": connector_id}


@router.post("/connectors/{connector_id}/sync")
def sync_connector_now(connector_id: str, request: Request):
    store = request.app.state.store
    current = store.get_connector(connector_id)
    if not current:
        raise HTTPException(404, "Connector not found")
    if current["status"] in ("queued", "running"):
        raise HTTPException(409, "Connector sync is already queued or running")
    updated = store.update_connector(connector_id, status="queued", last_error=None)
    request.app.state.connectors.notify()
    audit.log(store, auth.actor_from_request(request), "connector.sync", target=connector_id,
              detail={"name": current["name"]}, workspace_id=current["workspace_id"])
    return _connector_out(store, updated)


@router.get("/connectors/{connector_id}/pages")
def connector_pages(connector_id: str, request: Request):
    store = request.app.state.store
    if not store.get_connector(connector_id):
        raise HTTPException(404, "Connector not found")
    return store.list_connector_pages(connector_id)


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
    meta_key = f"{document_id}/meta.json"
    docstore = storage.get_storage()
    if docstore.exists(meta_key):
        docstore.write_text(meta_key, json.dumps(meta, indent=2))
    audit.log(request.app.state.store, auth.actor_from_request(request), "doc.agent",
              target=document_id, detail={"agent": body.agent},
              workspace_id=meta.get("workspace_id") or "default")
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
def start_eval(req: EvalRequest, request: Request):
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
    audit.log(request.app.state.store, auth.actor_from_request(request), "eval.start",
              detail={"model": req.model, "metrics": list(req.metrics), "backend": req.backend or None})
    return _eval_snapshot()


@router.post("/eval/stop")
def stop_eval(request: Request):
    with _eval_lock:
        proc = _eval["process"]
        if _eval["status"] != "running" or proc is None:
            raise HTTPException(409, "No evaluation is running")
        _eval["stopped"] = True
    proc.terminate()
    audit.log(request.app.state.store, auth.actor_from_request(request), "eval.stop")
    return {"status": "stopping"}


@router.get("/eval/status")
def eval_status():
    """Current or last evaluation: status, progress, log tail and scores."""
    return _eval_snapshot()


# ============================================================
# AUDIT LOG, USAGE & LIMITS, RETENTION (Phase 0 · PR 3)
# ============================================================
@router.get("/audit")
def audit_list(request: Request, limit: int = 100, offset: int = 0,
               workspace_id: str | None = None, action: str | None = None, search: str = ""):
    """Recent audit events (newest first) plus the distinct action names."""
    store = request.app.state.store
    entries = store.list_audit(min(max(limit, 1), 500), max(offset, 0), workspace_id, action, search)
    return {"entries": entries, "actions": store.audit_actions()}


@router.get("/usage")
def usage_report(request: Request, days: int = 14, workspace_id: str | None = None):
    """Token/cost usage for the admin page (today, per user, per model, per day)."""
    return usage.report(request.app.state.store, max(1, min(days, 90)), workspace_id)


class WorkspaceLimits(BaseModel):
    daily_request_quota: int | None = None      # None = env default; 0 = unlimited
    daily_cost_budget_usd: float | None = None


@router.put("/workspaces/{workspace_id}/limits")
def set_workspace_limits(workspace_id: str, body: WorkspaceLimits, request: Request):
    store = request.app.state.store
    if not store.get_workspace(workspace_id):
        raise HTTPException(404, "Workspace not found")
    if body.daily_request_quota is not None and body.daily_request_quota < 0:
        raise HTTPException(400, "daily_request_quota must be >= 0")
    if body.daily_cost_budget_usd is not None and body.daily_cost_budget_usd < 0:
        raise HTTPException(400, "daily_cost_budget_usd must be >= 0")
    workspace = store.update_workspace_limits(workspace_id, body.daily_request_quota,
                                              body.daily_cost_budget_usd)
    audit.log(store, auth.actor_from_request(request), "workspace.limits", target=workspace_id,
              detail=body.model_dump(), workspace_id=workspace_id)
    req_quota = workspace.get("daily_request_quota")
    cost_budget = workspace.get("daily_cost_budget_usd")
    return {**workspace, "effective": {
        "daily_request_quota": req_quota if req_quota is not None else usage.default_request_quota(),
        "daily_cost_budget_usd": cost_budget if cost_budget is not None else usage.default_cost_budget(),
    }}


@router.post("/retention/prune")
def run_retention_now(request: Request):
    """Delete traces/audit/usage rows past their retention windows, right now."""
    result = privacy.run_retention(request.app.state.store, "admin")
    audit.log(request.app.state.store, auth.actor_from_request(request), "retention.prune",
              detail=result)
    return result
