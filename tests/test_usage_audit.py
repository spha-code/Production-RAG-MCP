# tests/test_usage_audit.py - usage/cost, quotas, audit log, redaction, retention, DB rate limits
import io
import time

from fastapi.testclient import TestClient

from helpers import OWNER, sign_in
from backend import gemini_llm, privacy, usage
from backend.app import app
from backend.routes.upload import documents_metadata


def upload(client, name="note.txt", text="The capital of Ruritania is Zenda.", **data):
    from helpers import wait_upload
    response = client.post("/upload/", files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
                           data={"chunk_size": 500, "chunk_overlap": 50, **data})
    wait_upload(client, response)
    return response


def fake_llm_tokens(mock_llm, model="gemini-flash-lite-latest", tokens_in=1000, tokens_out=500):
    def fake(*a, **k):
        gemini_llm.last_usage.update(input_tokens=tokens_in, output_tokens=tokens_out)
        gemini_llm.last_call.update(model=model, provider="gemini")
        return "Mocked Gemini Response"

    mock_llm.side_effect = fake


def test_cost_estimate_uses_model_prices():
    assert usage.estimate_cost("gemini-flash-lite-latest", 1_000_000, 1_000_000) == 0.5
    assert usage.estimate_cost("local", 1_000_000, 1_000_000) == 0.0
    assert usage.estimate_cost("gemini-9-future", 1_000_000, 0) == 0.3   # generic gemini fallback


def test_chat_records_usage_tokens_and_cost(client, mock_llm):
    fake_llm_tokens(mock_llm)
    client.post("/chat", json={"query": "Hello there friend"})

    report = client.get("/admin/usage").json()
    today = report["totals_today"]
    assert today["requests"] == 1
    assert today["input_tokens"] == 1000 and today["output_tokens"] == 500
    expected = usage.estimate_cost("gemini-flash-lite-latest", 1000, 500)
    assert abs(today["cost_usd"] - expected) < 1e-9
    assert report["by_user"][0]["email"] == OWNER["email"]
    assert report["by_model"][0]["model"] == "gemini-flash-lite-latest"
    assert report["by_day"][0]["requests"] == 1
    assert report["defaults"]["daily_request_quota"] == 500

    # a cached answer still counts as a request but spends no tokens
    cached = client.post("/chat", json={"query": "Hello there friend"}).json()
    assert cached["cached"] is True
    today = client.get("/admin/usage").json()["totals_today"]
    assert today["requests"] == 2
    assert today["input_tokens"] == 1000 and today["output_tokens"] == 500


def test_daily_request_quota_blocks_the_user(client, mock_llm, monkeypatch):
    monkeypatch.setenv("DAILY_REQUEST_QUOTA", "2")
    assert client.post("/chat", json={"query": "first question here"}).status_code == 200
    assert client.post("/chat", json={"query": "second question here"}).status_code == 200

    r = client.post("/chat", json={"query": "third question here"})
    assert r.status_code == 429
    assert "Daily request quota reached (2/2)" in r.json()["detail"]
    assert int(r.headers["Retry-After"]) > 0

    # another account has its own daily quota
    client.post("/auth/logout")
    sign_in(client, email="second@example.com", password="second-pass-1", name="Second")
    assert client.post("/chat", json={"query": "first question here"}).status_code == 200


def test_daily_cost_budget_blocks_the_workspace(client, mock_llm, monkeypatch):
    monkeypatch.setenv("DAILY_COST_BUDGET_USD", "0.01")
    fake_llm_tokens(mock_llm, tokens_in=100_000, tokens_out=10_000)   # ~$0.014 with flash-lite prices

    assert client.post("/chat", json={"query": "Costly question one"}).status_code == 200
    r = client.post("/chat", json={"query": "Costly question two"})
    assert r.status_code == 429
    assert "Daily cost budget reached" in r.json()["detail"]


def test_workspace_limits_override_env_defaults(client, mock_llm, monkeypatch):
    monkeypatch.setenv("DAILY_REQUEST_QUOTA", "1")
    assert client.post("/chat", json={"query": "First question here"}).status_code == 200
    assert client.post("/chat", json={"query": "Second question here"}).status_code == 429

    r = client.put("/admin/workspaces/default/limits",
                   json={"daily_request_quota": 0, "daily_cost_budget_usd": 0})
    assert r.status_code == 200
    assert r.json()["effective"]["daily_request_quota"] == 0
    assert r.json()["effective"]["daily_cost_budget_usd"] == 0.0
    assert client.post("/chat", json={"query": "Third question here"}).status_code == 200

    assert client.put("/admin/workspaces/default/limits",
                      json={"daily_request_quota": -1}).status_code == 400
    assert client.put("/admin/workspaces/nope/limits",
                      json={"daily_request_quota": 1}).status_code == 404


def test_audit_log_records_auth_documents_chat_and_admin(client, mock_llm):
    upload(client, "note.txt")
    client.post("/chat", json={"query": "Hello there friend"})
    ws = client.post("/admin/workspaces", json={"name": "Audit WS"}).json()
    doc_id = client.get("/upload/documents").json()["documents"][0]["document_id"]
    assert client.delete(f"/upload/documents/{doc_id}").status_code == 200

    data = client.get("/admin/audit").json()
    actions = [e["action"] for e in data["entries"]]
    for expected in ("auth.register", "doc.upload", "chat.ask", "workspace.create", "doc.delete"):
        assert expected in actions, actions

    upload_entry = next(e for e in data["entries"] if e["action"] == "doc.upload")
    assert upload_entry["actor"] == OWNER["email"]
    assert upload_entry["workspace_id"] == "default"
    assert upload_entry["detail"]["filename"] == "note.txt"
    ws_entry = next(e for e in data["entries"] if e["action"] == "workspace.create")
    assert ws_entry["target"] == ws["id"]

    # filters
    only_ws = client.get("/admin/audit", params={"workspace_id": ws["id"]}).json()["entries"]
    assert [e["action"] for e in only_ws] == ["workspace.create"]
    searched = client.get("/admin/audit", params={"search": "doc.delete"}).json()["entries"]
    assert any(e["action"] == "doc.delete" for e in searched)

    # failed logins are audited too
    client.post("/auth/logout")
    assert client.post("/auth/login", json={"email": OWNER["email"], "password": "wrong-pass"}).status_code == 401
    assert client.post("/auth/login", json={"email": OWNER["email"], "password": OWNER["password"]}).status_code == 200
    entries = client.get("/admin/audit", params={"action": "auth.login_failed"}).json()["entries"]
    assert entries and entries[0]["target"] == OWNER["email"]


def test_trace_storage_redacts_pii_and_secrets(client, mock_llm):
    question = "Email me at jane.doe@example.com about card 4111 1111 1111 1111"
    data = client.post("/chat", json={"query": question}).json()
    trace = client.get(f"/admin/traces/{data['trace_id']}").json()
    blob = str(trace)
    assert "jane.doe@example.com" not in blob
    assert "4111 1111 1111 1111" not in blob
    assert "[REDACTED_EMAIL]" in trace["input"]["query"]
    assert "[REDACTED_NUMBER]" in trace["input"]["query"]
    # the model still received the real question; only the stored trace is redacted
    assert "jane.doe@example.com" in mock_llm.call_args.args[0]
    # the audit entry for the question is redacted as well
    entry = client.get("/admin/audit", params={"action": "chat.ask"}).json()["entries"][0]
    assert "jane.doe@example.com" not in str(entry)


def test_redact_helper_masks_keys_tokens_and_phones():
    text = ("key AIzaSyB1234567890abcdefghijklmnop and sk-1234567890abcdefghij "
            "token Bearer abcdef1234567890 mail a.b@c.de phone +49 30 1234567")
    out = privacy.redact(text)
    for secret in ("AIzaSy", "sk-1234567890", "abcdef1234567890", "a.b@c.de", "+49 30 1234567"):
        assert secret not in out
    assert "[REDACTED_KEY]" in out and "[REDACTED_EMAIL]" in out and "[REDACTED_TOKEN]" in out


def test_retention_prunes_old_traces_audit_and_usage(client, mock_llm, monkeypatch):
    data = client.post("/chat", json={"query": "Hello there friend"}).json()
    store = client.app.state.store
    age = 10 * 86400
    store._run("UPDATE usage_events SET ts = ts - ?", (age,))
    store._run("UPDATE audit_log SET ts = ts - ?", (age,))
    store._run("UPDATE traces SET started_at = started_at - ?", (age,))

    monkeypatch.setenv("TRACE_RETENTION_DAYS", "7")
    monkeypatch.setenv("AUDIT_RETENTION_DAYS", "365")
    first = client.post("/admin/retention/prune").json()
    # traces older than 7 days go; 10-day-old audit/usage rows stay inside the 365-day window
    assert first["traces"] == 1 and first["usage"] == 0 and first["audit"] == 0
    assert client.get(f"/admin/traces/{data['trace_id']}").status_code == 404

    # with a shorter audit window the 10-day-old audit rows go too
    monkeypatch.setenv("AUDIT_RETENTION_DAYS", "5")
    second = client.post("/admin/retention/prune").json()
    assert second["audit"] >= 1 and second["usage"] >= 1
    # the prune itself was audited (and the new audit row is recent)
    assert client.get("/admin/audit").json()["entries"]


def test_rate_limiter_is_stored_in_sqlite_and_survives_restart(tmp_path, monkeypatch, mock_llm):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    documents_metadata.clear()
    monkeypatch.setenv("RATE_LIMIT_CHAT", "2")

    with TestClient(app) as first:
        sign_in(first)
        assert first.post("/chat", json={"query": "one"}).status_code == 200
        assert first.post("/chat", json={"query": "two"}).status_code == 200

    with TestClient(app) as second:      # same DB: the window survived the restart
        sign_in(second)
        r = second.post("/chat", json={"query": "three"})
        assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
        # another client IP has its own budget
        assert second.post("/chat", json={"query": "four"},
                           headers={"X-Real-IP": "10.0.0.7"}).status_code == 200
    documents_metadata.clear()
