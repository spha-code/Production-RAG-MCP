"""Local user accounts, sessions and roles (Phase 0).

Passwords are hashed with stdlib scrypt (no extra dependency). A signed-in
browser gets a random opaque session token in an HttpOnly, SameSite=Lax cookie;
only the SHA-256 of the token is stored in SQLite (auth_sessions), so a database
leak does not expose active sessions. Sessions are revocable and expire.

Roles are per workspace: owner > admin > editor > viewer. Platform admins
(is_platform_admin) may use /admin. The legacy ADMIN_API_KEY still works for
/admin and destructive document actions, for scripts and existing deployments.
"""
import base64
import hashlib
import hmac
import os
import re
import secrets
import time

from fastapi import HTTPException, Request, Response

COOKIE_NAME = "rag_auth"
SESSION_DAYS = 30
ROLES = ("owner", "admin", "editor", "viewer")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------- passwords ----------
def hash_password(password: str) -> str:
    n, r, p = 2 ** 14, 8, 1
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_b64, hash_b64 = (stored or "").split("$")
        if algo != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected))
        return hmac.compare_digest(dk, expected)
    except (ValueError, TypeError):
        return False


def validate_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not _EMAIL_RE.match(email) or len(email) > 254:
        raise HTTPException(400, "Enter a valid email address")
    return email


def validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    if len(password) > 200:
        raise HTTPException(400, "Password is too long")
    return password


# ---------- sessions ----------
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cookie_secure() -> bool:
    return os.getenv("COOKIE_SECURE", "false").strip().lower() in ("1", "true", "yes", "on")


def start_session(store, response: Response, user_id: str) -> None:
    token = secrets.token_urlsafe(32)
    store.create_auth_session(_token_hash(token), user_id, time.time() + SESSION_DAYS * 86400)
    response.set_cookie(COOKIE_NAME, token, max_age=SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=_cookie_secure(), path="/")


def end_session(request: Request, response: Response) -> None:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        request.app.state.store.delete_auth_session(_token_hash(token))
    response.delete_cookie(COOKIE_NAME, path="/")


# ---------- request helpers / dependencies ----------
def user_from_request(request: Request) -> dict | None:
    """The signed-in, enabled user row, or None. Reads the session cookie."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    store = request.app.state.store
    session = store.get_auth_session(_token_hash(token))
    if not session or session["expires_at"] < time.time():
        return None
    user = store.get_user(session["user_id"])
    if not user or user["disabled"]:
        return None
    return user


def public_user(user: dict) -> dict:
    """A user row safe to send to the browser (never includes the password hash)."""
    return {
        "id": user["id"], "email": user["email"], "name": user.get("name") or "",
        "is_platform_admin": bool(user.get("is_platform_admin")),
        "disabled": bool(user.get("disabled")),
        "created_at": user.get("created_at"), "last_login_at": user.get("last_login_at"),
    }


def require_user(request: Request) -> dict:
    user = user_from_request(request)
    if not user:
        raise HTTPException(401, "Sign in required")
    return user


def require_platform_admin(request: Request) -> dict:
    user = user_from_request(request)
    if not user:
        raise HTTPException(401, "Sign in required")
    if not user["is_platform_admin"]:
        raise HTTPException(403, "Platform admin role required")
    return user


# ---------- actors: signed-in user or legacy X-Admin-Key (scripts/MCP) ----------
def machine_admin(request: Request) -> dict | None:
    """The legacy ADMIN_API_KEY acting as a machine platform admin, or None."""
    from fastapi import Request as _Req  # noqa: F401  (documentation only)

    expected = os.getenv("ADMIN_API_KEY", "")
    given = request.headers.get("x-admin-key", "")
    if expected and given and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8")):
        return {"id": None, "email": "admin-key", "name": "Admin key", "is_platform_admin": True,
                "disabled": False, "machine": True}
    return None


def actor_from_request(request: Request) -> dict | None:
    return user_from_request(request) or machine_admin(request)


def require_actor(request: Request) -> dict:
    actor = actor_from_request(request)
    if not actor:
        raise HTTPException(401, "Sign in required")
    return actor


# ---------- workspaces & document access ----------
def resolve_workspace(store, actor: dict, requested: str | None = None) -> tuple[str, str]:
    """(workspace_id, role) for this actor. Defaults to their first workspace."""
    if requested:
        workspace = store.get_workspace(requested)
        if not workspace:
            raise HTTPException(404, "Workspace not found")
        if actor.get("id"):
            membership = store.get_membership(requested, actor["id"])
            if membership:
                return requested, membership["role"]
        if actor.get("is_platform_admin"):
            return requested, "owner"
        raise HTTPException(403, "You are not a member of this workspace")

    if actor.get("id"):
        workspaces = store.list_user_workspaces(actor["id"])
        if workspaces:
            return workspaces[0]["id"], workspaces[0]["role"]
    if actor.get("is_platform_admin"):
        store.ensure_default_workspace()
        return store.DEFAULT_WORKSPACE, "owner"
    raise HTTPException(403, "You do not belong to a workspace")


def can_edit(role: str, actor: dict | None = None) -> bool:
    return role in ("owner", "admin", "editor") or bool(actor and actor.get("is_platform_admin"))


def can_admin(role: str, actor: dict | None = None) -> bool:
    return role in ("owner", "admin") or bool(actor and actor.get("is_platform_admin"))


def doc_workspace(meta: dict) -> str:
    return meta.get("workspace_id") or "default"


def can_see_document(actor: dict, workspace_id: str, role: str, meta: dict) -> bool:
    """ACL: workspace members see workspace documents; private documents only
    their uploader and the workspace's admins/owners (and platform admins)."""
    if doc_workspace(meta) != workspace_id:
        return False
    if actor.get("is_platform_admin") or role in ("owner", "admin"):
        return True
    if (meta.get("visibility") or "workspace") == "workspace":
        return True
    return bool(actor.get("id")) and meta.get("uploaded_by") == actor.get("id")


def visible_documents(actor: dict, workspace_id: str, role: str, documents_metadata: dict) -> dict:
    return {doc_id: meta for doc_id, meta in documents_metadata.items()
            if can_see_document(actor, workspace_id, role, meta)}


def document_access(store, actor: dict, document_id: str, documents_metadata: dict,
                    admin: bool = False) -> tuple[dict, str, str]:
    """Find a document the actor may access; raise 404/403 otherwise.

    Returns (meta, workspace_id, role). Missing documents and documents in
    another workspace both answer 404, so ids cannot be probed across tenants.
    """
    meta = documents_metadata.get(document_id)
    if not meta:
        raise HTTPException(404, "Document not found")
    workspace_id = doc_workspace(meta)
    if not store.get_workspace(workspace_id):
        raise HTTPException(404, "Document not found")
    if actor.get("is_platform_admin"):
        role = "owner"
    else:
        membership = store.get_membership(workspace_id, actor["id"]) if actor.get("id") else None
        if not membership:
            raise HTTPException(404, "Document not found")
        role = membership["role"]
    if not can_see_document(actor, workspace_id, role, meta):
        raise HTTPException(404, "Document not found")
    if admin and role not in ("owner", "admin"):
        raise HTTPException(403, "Workspace admin role required")
    return meta, workspace_id, role
