# tests/test_auth.py - local accounts, sessions, RBAC, users & workspaces admin (Phase 0)
from backend import auth


def register(anon_client, email="owner@example.com", password="correct-horse", name="Owner"):
    return anon_client.post("/auth/register", json={"email": email, "password": password, "name": name})


def test_password_hashing_roundtrips_and_rejects_wrong_passwords():
    stored = auth.hash_password("s3cret-pass")
    assert stored.startswith("scrypt$")
    assert auth.verify_password("s3cret-pass", stored)
    assert not auth.verify_password("wrong", stored)
    assert not auth.verify_password("s3cret-pass", "garbage")
    assert auth.hash_password("s3cret-pass") != stored        # fresh salt every time


def test_first_user_becomes_platform_admin_and_owns_default_workspace(anon_client):
    r = register(anon_client)
    assert r.status_code == 200
    data = r.json()
    assert data["user"]["email"] == "owner@example.com"
    assert data["user"]["is_platform_admin"] is True
    assert "password_hash" not in data["user"]
    assert [(w["id"], w["role"]) for w in data["workspaces"]] == [("default", "owner")]

    cookie = r.headers.get("set-cookie", "").lower()
    assert "rag_auth=" in cookie and "httponly" in cookie and "samesite=lax" in cookie

    me = anon_client.get("/auth/me").json()
    assert me["user"]["email"] == "owner@example.com"
    assert me["needs_setup"] is False
    assert me["workspaces"][0]["id"] == "default"


def test_second_user_gets_a_personal_workspace_and_no_admin_rights(anon_client):
    register(anon_client)
    r = register(anon_client, "second@example.com", name="Second")
    assert r.status_code == 200
    data = r.json()
    assert data["user"]["is_platform_admin"] is False
    assert len(data["workspaces"]) == 1
    assert data["workspaces"][0]["id"] != "default"
    assert data["workspaces"][0]["role"] == "owner"
    assert data["workspaces"][0]["name"] == "Second's workspace"


def test_duplicate_email_is_rejected(anon_client):
    register(anon_client)
    assert register(anon_client, "OWNER@example.com").status_code == 409


def test_weak_password_and_bad_email_are_rejected(anon_client):
    assert anon_client.post("/auth/register", json={"email": "not-an-email", "password": "longenough"}).status_code == 400
    assert anon_client.post("/auth/register", json={"email": "a@b.co", "password": "short"}).status_code == 400


def test_login_logout_and_wrong_password(anon_client):
    register(anon_client)
    assert anon_client.post("/auth/logout").json() == {"ok": True}
    assert anon_client.get("/auth/me").json()["user"] is None

    assert anon_client.post("/auth/login", json={"email": "owner@example.com", "password": "wrong-pass"}).status_code == 401
    r = anon_client.post("/auth/login", json={"email": "Owner@Example.com", "password": "correct-horse"})
    assert r.status_code == 200 and r.json()["user"]["email"] == "owner@example.com"
    assert anon_client.get("/auth/me").json()["user"]["email"] == "owner@example.com"

    anon_client.post("/auth/logout")
    assert anon_client.get("/auth/me").json()["user"] is None


def test_registration_can_be_closed_but_first_account_still_works(anon_client, monkeypatch):
    monkeypatch.setenv("ALLOW_REGISTRATION", "false")
    assert register(anon_client).status_code == 200          # bootstrap owner always possible
    assert register(anon_client, "late@example.com").status_code == 403


def test_platform_admin_session_opens_admin_api_without_key(anon_client):
    register(anon_client)
    assert anon_client.get("/admin/users").status_code == 200
    assert anon_client.get("/admin/workspaces").status_code == 200
    anon_client.post("/auth/logout")
    assert anon_client.get("/admin/users").status_code == 503   # ADMIN_API_KEY unset, not signed in


def test_regular_user_is_forbidden_from_admin_api(anon_client):
    register(anon_client)
    anon_client.post("/auth/logout")
    register(anon_client, "user@example.com", name="User")
    assert anon_client.get("/admin/users").status_code == 403


def test_admin_creates_user_and_manages_workspace_members(anon_client):
    register(anon_client)
    ws = anon_client.post("/admin/workspaces", json={"name": "Cardiology"}).json()
    assert ws["name"] == "Cardiology" and ws["members"][0]["role"] == "owner"

    created = anon_client.post("/admin/users", json={"email": "doc@example.com", "password": "doctor-pass",
                                                "name": "Dr. House", "workspace_id": ws["id"], "role": "editor"})
    assert created.status_code == 200
    uid = created.json()["id"]
    assert created.json()["workspaces"][0]["role"] == "editor"

    assert anon_client.post("/admin/users", json={"email": "doc@example.com",
                                             "password": "doctor-pass"}).status_code == 409
    assert anon_client.post("/admin/users", json={"email": "x@example.com", "password": "doctor-pass",
                                             "role": "superuser"}).status_code == 400

    ws2 = anon_client.post("/admin/workspaces", json={"name": "Research"}).json()
    r = anon_client.put(f"/admin/workspaces/{ws2['id']}/members/{uid}", json={"role": "viewer"})
    assert r.status_code == 200 and any(m["user_id"] == uid and m["role"] == "viewer" for m in r.json()["members"])
    r = anon_client.put(f"/admin/workspaces/{ws2['id']}/members/{uid}", json={"role": "admin"})
    assert any(m["user_id"] == uid and m["role"] == "admin" for m in r.json()["members"])
    r = anon_client.delete(f"/admin/workspaces/{ws2['id']}/members/{uid}")
    assert r.status_code == 200 and not any(m["user_id"] == uid for m in r.json()["members"])

    # the last owner of a workspace cannot be removed or demoted
    me = anon_client.get("/auth/me").json()["user"]
    assert anon_client.delete(f"/admin/workspaces/{ws['id']}/members/{me['id']}").status_code == 400
    assert anon_client.put(f"/admin/workspaces/{ws['id']}/members/{me['id']}", json={"role": "viewer"}).status_code == 400


def test_admin_can_disable_users_and_reset_passwords_but_not_self(anon_client):
    owner = register(anon_client).json()["user"]
    created = anon_client.post("/admin/users",
                          json={"email": "bob@example.com", "password": "bob-password"}).json()

    assert anon_client.put(f"/admin/users/{owner['id']}", json={"disabled": True}).status_code == 400
    assert anon_client.put(f"/admin/users/{owner['id']}", json={"is_platform_admin": False}).status_code == 400

    anon_client.post("/auth/logout")
    assert anon_client.post("/auth/login", json={"email": "bob@example.com", "password": "bob-password"}).status_code == 200
    anon_client.post("/auth/logout")
    assert anon_client.post("/auth/login", json={"email": owner["email"], "password": "correct-horse"}).status_code == 200

    assert anon_client.put(f"/admin/users/{created['id']}", json={"disabled": True}).status_code == 200
    anon_client.post("/auth/logout")
    assert anon_client.post("/auth/login", json={"email": "bob@example.com", "password": "bob-password"}).status_code == 403

    anon_client.post("/auth/login", json={"email": owner["email"], "password": "correct-horse"})
    anon_client.put(f"/admin/users/{created['id']}", json={"disabled": False})
    assert anon_client.post(f"/admin/users/{created['id']}/password",
                       json={"password": "new-password"}).status_code == 200
    assert anon_client.post("/auth/login", json={"email": "bob@example.com", "password": "bob-password"}).status_code == 401
    assert anon_client.post("/auth/login", json={"email": "bob@example.com", "password": "new-password"}).status_code == 200
