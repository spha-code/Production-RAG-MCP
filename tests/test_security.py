# tests/test_security.py - limits, rate limiting, admin-only deletes, headers, CORS
import io
from pathlib import Path


def _upload(client, name="a.txt", text="Some text about statins and LDL cholesterol.", **kw):
    from helpers import wait_upload
    response = client.post("/upload/", files={"file": (name, io.BytesIO(text.encode()), "text/plain")}, **kw)
    wait_upload(client, response)
    return response


def test_too_long_question_is_rejected(client, mock_llm, monkeypatch):
    monkeypatch.setenv("MAX_QUERY_CHARS", "50")
    assert client.post("/chat", json={"query": "x" * 51}).status_code == 400
    assert client.post("/search", json={"query": "x" * 51}).status_code == 400
    mock_llm.assert_not_called()


def test_too_large_upload_is_rejected_and_nothing_is_kept(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    r = _upload(client, text="a" * (1024 * 1024 + 10))
    assert r.status_code == 413
    assert client.get("/upload/documents").json()["total_documents"] == 0


def test_chat_is_rate_limited_per_client(client, mock_llm, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_CHAT", "3")
    codes = [client.post("/chat", json={"query": f"hello number {i}"}).status_code for i in range(4)]
    assert codes == [200, 200, 200, 429]
    r = client.post("/chat", json={"query": "again"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    # another client (behind nginx: X-Real-IP) has its own budget
    assert client.post("/chat", json={"query": "hi"}, headers={"X-Real-IP": "10.0.0.9"}).status_code == 200


def test_deleting_a_document_needs_the_admin_key_once_configured(client, monkeypatch):
    doc_id = _upload(client).json()["document_id"]
    client.post("/auth/logout")        # signed-out caller: only the key can delete now
    monkeypatch.setenv("ADMIN_API_KEY", "k3y")
    assert client.delete(f"/upload/documents/{doc_id}").status_code == 401
    assert client.delete(f"/upload/documents/{doc_id}", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.delete(f"/upload/documents/{doc_id}", headers={"X-Admin-Key": "k3y"}).status_code == 200


def test_bad_upload_metadata_is_a_400_not_a_crash(client):
    assert _upload(client, data={"metadata": "{not json"}).status_code == 400
    assert _upload(client, data={"metadata": '{"nested": {"a": 1}}'}).status_code == 400
    assert _upload(client, data={"metadata": '{"topic": "lipids"}'}).status_code == 200


def test_security_headers_and_no_store_on_private_data(client, mock_llm):
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    sid = client.post("/chat", json={"query": "hello there"}).json()["session_id"]
    assert client.get(f"/sessions/{sid}").headers["Cache-Control"] == "no-store"


def test_cors_allows_only_configured_origins(client):
    ok = client.options("/chat", headers={"Origin": "http://localhost", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost"
    evil = client.options("/chat", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in evil.headers


def test_dev_proxy_does_not_inject_the_admin_key(monkeypatch):
    """Port 8010 may be tunnelled: the proxy must not authenticate for the browser."""
    from starlette.testclient import TestClient as StarletteClient

    from scripts import dev_server

    seen = {}

    async def fake_backend(scope, receive, send):
        seen.update(dict(scope["headers"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    monkeypatch.setattr(dev_server, "backend", fake_backend)
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    StarletteClient(dev_server.app).get("/api/admin/sessions")
    assert b"x-admin-key" not in seen


def test_admin_page_keeps_the_key_in_session_storage_only():
    """The key is forgotten when the tab closes; never left in localStorage."""
    js = (Path(__file__).parent.parent / "web" / "admin.js").read_text(encoding="utf-8")
    assert "sessionStorage.setItem('adminKey'" in js
    assert "sessionStorage.getItem('adminKey')" in js
    assert "localStorage.setItem('adminKey'" not in js
    assert "localStorage.getItem('adminKey')" not in js
