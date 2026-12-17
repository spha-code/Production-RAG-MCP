"""Shared auth helpers for tests (used by conftest and tests that boot their own TestClient)."""
OWNER = {"email": "owner@test.local", "password": "owner-test-pass", "name": "Test Owner"}


def register(client, email=OWNER["email"], password=OWNER["password"], name=OWNER["name"]):
    return client.post("/auth/register", json={"email": email, "password": password, "name": name})


def sign_in(client, email=OWNER["email"], password=OWNER["password"], name=OWNER["name"]):
    """Register the account if needed, then log in. Returns the profile JSON."""
    r = register(client, email, password, name)
    if r.status_code == 409:
        r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"sign-in failed: {r.status_code} {r.text}"
    return r.json()
