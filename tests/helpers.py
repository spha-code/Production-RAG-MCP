"""Shared auth/upload helpers for tests (used by conftest and tests that boot their own TestClient)."""
import io
import time

OWNER = {"email": "owner@test.local", "password": "owner-test-pass", "name": "Test Owner"}

TERMINAL_JOB_STATES = ("ready", "failed", "cancelled")


def wait_for_job(client, job_id, timeout: float = 30.0):
    """Poll an ingestion job until it reaches a terminal state; returns the job."""
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        response = client.get(f"/upload/jobs/{job_id}")
        assert response.status_code == 200, f"job poll failed: {response.status_code} {response.text}"
        last = response.json()
        if last["status"] in TERMINAL_JOB_STATES:
            return last
        time.sleep(0.05)
    raise AssertionError(f"ingestion job {job_id} did not finish in {timeout}s (last={last})")


def wait_upload(client, response, timeout: float = 30.0):
    """If `response` is a queued upload (200 + job_id), wait until ingestion ends.
    Returns (response, job_or_None). Non-200 responses (409/413/...) pass through."""
    if response.status_code != 200:
        return response, None
    try:
        job_id = response.json().get("job_id")
    except Exception:
        job_id = None
    if not job_id:
        return response, None
    return response, wait_for_job(client, job_id, timeout)


def upload_file(client, name, content_bytes, content_type="text/plain", **data):
    """Upload a file, wait for its background ingestion job, return the response."""
    files = {"file": (name, io.BytesIO(content_bytes), content_type)}
    payload = {"chunk_size": 500, "chunk_overlap": 50, **data}
    response = client.post("/upload/", files=files, data=payload)
    wait_upload(client, response)
    return response


def register(client, email=OWNER["email"], password=OWNER["password"], name=OWNER["name"]):
    return client.post("/auth/register", json={"email": email, "password": password, "name": name})


def sign_in(client, email=OWNER["email"], password=OWNER["password"], name=OWNER["name"]):
    """Register the account if needed, then log in. Returns the profile JSON."""
    r = register(client, email, password, name)
    if r.status_code == 409:
        r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"sign-in failed: {r.status_code} {r.text}"
    return r.json()
