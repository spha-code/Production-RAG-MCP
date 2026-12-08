# backend/routes/admin.py - session administration and trace inspection
"""
Every /admin endpoint needs the header  X-Admin-Key: <ADMIN_API_KEY>.
If ADMIN_API_KEY is not set the admin API is switched off (503), so it is
never open by accident. The key is compared in constant time.
"""
import hmac
import json
import os
from pathlib import Path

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
