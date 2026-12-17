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
