# backend/routes/auth.py - local accounts: register, login, logout, me (Phase 0)
import os

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from backend import audit, auth, security

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


def registration_open() -> bool:
    """ALLOW_REGISTRATION=false closes self-registration; the first account can
    always be created so a fresh install has an owner."""
    return os.getenv("ALLOW_REGISTRATION", "true").strip().lower() not in ("0", "false", "no", "off")


def _profile(store, user: dict) -> dict:
    return {"user": auth.public_user(user), "workspaces": store.list_user_workspaces(user["id"])}


@router.get("/me")
def me(request: Request):
    """Current login state. Always 200 so the UI can show login vs first-run setup."""
    store = request.app.state.store
    user = auth.user_from_request(request)
    return {
        "user": auth.public_user(user) if user else None,
        "workspaces": store.list_user_workspaces(user["id"]) if user else [],
        "needs_setup": store.count_users() == 0,
        "registration_open": registration_open(),
    }


@router.post("/register", dependencies=[Depends(security.limit_auth)])
def register(req: RegisterRequest, request: Request, response: Response):
    """Create a local account.

    The first account ever becomes platform admin and owns the default
    workspace (existing data will live there). Later accounts get their own
    personal workspace and no platform-admin rights.
    """
    store = request.app.state.store
    email = auth.validate_email(req.email)
    password = auth.validate_password(req.password)
    name = (req.name or "").strip()[:80] or email.split("@")[0]
    first = store.count_users() == 0
    if not first and not registration_open():
        raise HTTPException(403, "Registration is closed — ask an admin to create an account")
    if store.get_user_by_email(email):
        raise HTTPException(409, "An account with this email already exists")
    user = store.create_user(email, name, auth.hash_password(password), is_platform_admin=first)
    if not user:
        raise HTTPException(409, "An account with this email already exists")
    if first:
        store.ensure_default_workspace()
        store.add_member(store.DEFAULT_WORKSPACE, user["id"], "owner")
    else:
        store.create_workspace(f"{name}'s workspace", owner_id=user["id"])
    store.touch_login(user["id"])
    auth.start_session(store, response, user["id"])
    audit.log(store, user, "auth.register", target=user["id"],
              detail={"email": email, "platform_admin": first})
    return _profile(store, store.get_user(user["id"]))


@router.post("/login", dependencies=[Depends(security.limit_auth)])
def login(req: LoginRequest, request: Request, response: Response):
    store = request.app.state.store
    email = (req.email or "").strip().lower()
    user = store.get_user_by_email(email)
    if not user or not auth.verify_password(req.password or "", user["password_hash"]):
        audit.log(store, None, "auth.login_failed", target=email, actor_label="anonymous")
        raise HTTPException(401, "Wrong email or password")
    if user["disabled"]:
        audit.log(store, None, "auth.login_failed", target=email, actor_label="anonymous",
                  detail={"reason": "disabled"})
        raise HTTPException(403, "This account is disabled")
    store.touch_login(user["id"])
    auth.start_session(store, response, user["id"])
    audit.log(store, user, "auth.login", target=user["id"])
    return _profile(store, user)


@router.post("/logout")
def logout(request: Request, response: Response):
    user = auth.user_from_request(request)
    auth.end_session(request, response)
    if user:
        audit.log(request.app.state.store, user, "auth.logout", target=user["id"])
    return {"ok": True}
