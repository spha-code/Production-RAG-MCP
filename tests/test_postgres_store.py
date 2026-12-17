# tests/test_postgres_store.py - the metadata store against real PostgreSQL (Phase 1 · PR 7)
"""
Skipped unless a PostgreSQL server is available:
  * TEST_POSTGRES_URL=postgresql://user:pass@host:5432/db  (CI service / docker compose)
  * or the optional `pgserver` package is importable (embedded PostgreSQL, Python 3.12)

Every test starts from a clean schema and exercises the same Store methods the
app uses, plus the full FastAPI chat pipeline with DATABASE_URL set.
"""
import io
import os
import tempfile

import pytest


def _reset(url: str) -> None:
    import psycopg
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
        conn.execute("CREATE SCHEMA public")


@pytest.fixture(scope="module")
def pg_url():
    url = os.getenv("TEST_POSTGRES_URL")
    if url:
        yield url
        return
    try:
        import pgserver
    except ImportError:
        pytest.skip("no PostgreSQL: set TEST_POSTGRES_URL or install pgserver (Python 3.12)")
    folder = tempfile.mkdtemp(prefix="rag_pg_")
    server = pgserver.get_server(os.path.join(folder, "pgdata"), cleanup_mode="delete")
    try:
        yield server.get_uri()
    finally:
        server.cleanup()


@pytest.fixture
def pg_store(pg_url, monkeypatch):
    from backend.store import Store
    _reset(pg_url)
    monkeypatch.setenv("DATABASE_URL", pg_url)
    store = Store("ignored.db")
    assert store.backend == "postgres"
    yield store
    store.close()


def test_crud_sessions_messages_traces_and_shares(pg_store):
    store = pg_store
    store.ensure_default_workspace()
    user = store.create_user("a@example.com", "A", "hash", is_platform_admin=True)
    assert user and user["email"] == "a@example.com"
    assert store.create_user("a@example.com", "Duplicate", "hash") is None       # unique -> IntegrityError path
    ws = store.create_workspace("Clinic", user["id"])
    assert store.get_membership(ws["id"], user["id"])["role"] == "owner"
    store.add_member(ws["id"], user["id"], "editor")                              # ON CONFLICT DO UPDATE
    assert store.get_membership(ws["id"], user["id"])["role"] == "editor"
    assert [w["name"] for w in store.list_user_workspaces(user["id"])] == ["Clinic"]

    session_id = store.ensure_session(None, title="Kidney questions", agent="general",
                                      user_id=user["id"], workspace_id=ws["id"])
    store.ensure_session(session_id, title="ignored", user_id=user["id"], workspace_id=ws["id"])
    store.add_message(session_id, "user", "What is the dose?")
    store.add_message(session_id, "assistant", "5 mg", trace_id="t1")
    store.add_message(session_id, "user", "And the side effects?")
    store.add_message(session_id, "assistant", "Nausea", trace_id="t2")
    assert store.history(session_id, turns=2) == [
        {"user": "What is the dose?", "bot": "5 mg"},
        {"user": "And the side effects?", "bot": "Nausea"},
    ]
    assert store.delete_last_exchange(session_id) == 2
    assert store.history(session_id) == [{"user": "What is the dose?", "bot": "5 mg"}]

    store.save_trace({"id": "t1", "session_id": session_id, "name": "chat", "input": {"q": "dose"},
                      "output": {"mode": "rag", "sources": [{"file": "a.pdf"}]}, "status": "ok",
                      "started_at": 1.0, "duration_ms": 12.0, "meta": {"a": 1}}, [
        {"key": "root", "name": "chat", "started_at": 1.0, "duration_ms": 12.0, "status": "ok"},
        {"key": "llm", "parent": "root", "name": "llm", "started_at": 1.1, "duration_ms": 5.0, "status": "ok"},
    ], workspace_id=ws["id"], user_id=user["id"])
    trace = store.get_trace("t1")
    assert trace["input"] == {"q": "dose"} and trace["output"]["sources"][0]["file"] == "a.pdf"
    assert [s["name"] for s in trace["spans"]] == ["chat", "llm"]
    assert trace["spans"][1]["parent_id"] == trace["spans"][0]["id"]
    # saving the same trace id again replaces it (INSERT OR REPLACE)
    store.save_trace({**trace, "status": "error", "error": "boom", "output": {"mode": "rag"}},
                     [{"key": "root", "name": "chat", "started_at": 1.0, "duration_ms": 1.0, "status": "error"}],
                     workspace_id=ws["id"], user_id=user["id"])
    assert store.get_trace("t1")["status"] == "error" and store.get_trace("t1")["error"] == "boom"
    assert store.list_traces(workspace_id=ws["id"], status="error")[0]["id"] == "t1"
    assert store.list_sessions(workspace_id=ws["id"], user_id=user["id"], search="kidney")[0]["messages"] == 2
    assert store.list_sessions(search="KIDNEY")[0]["id"] == session_id      # case-insensitive LIKE

    loaded = store.get_session(session_id)
    assert loaded["messages"][0]["content"] == "What is the dose?"

    assert store.add_feedback("t1", -1, "wrong")
    assert store.get_trace("t1")["feedback"][0]["comment"] == "wrong"
    store.create_session_share("tok", session_id, user["id"])
    store.create_session_share("tok", session_id, user["id"])                    # replace same token
    assert store.get_shared_session("tok")["id"] == session_id
    assert store.get_session_share(session_id)["token"] == "tok"
    assert store.delete_session_share(session_id) is True
    assert store.get_shared_session("tok") is None

    assert store.rename_session(session_id, "Renamed") is True
    assert store.get_session_owner(session_id)["workspace_id"] == ws["id"]
    assert store.delete_session(session_id) is True
    assert store.get_session(session_id) is None
    assert store.get_trace("t1") is None


def test_usage_audit_rate_events_and_retention_queries(pg_store):
    store = pg_store
    now = 1_700_000_000.0
    store.add_usage("u1", "w1", "chat", "gemini-flash-lite", "gemini", 100, 20, 0.0001, 12.0)
    store.add_usage("u1", "w2", "chat", "local", "local", 50, 0, 0.0, 5.0)
    assert store.count_user_requests("u1", 0) == 2
    assert store.workspace_cost_since("w1", 0) == pytest.approx(0.0001)
    assert store.usage_totals(0, workspace_id="w1")["requests"] == 1
    users = store.usage_by_user(0)
    assert len(users) == 1 and users[0]["email"] == "u1"
    assert {row["model"] for row in store.usage_by_model(0)} == {"gemini-flash-lite", "local"}
    days = store.usage_by_day(0)
    assert len(days) == 1 and len(days[0]["day"]) == 10 and days[0]["tokens"] == 170

    store.add_audit("u1", "a@example.com", "w1", "doc.upload", "d1", {"filename": "a.pdf"})
    store.add_audit("u1", "b@example.com", "w2", "doc.delete", "d2", None)
    assert store.audit_actions() == ["doc.delete", "doc.upload"]
    assert store.list_audit(search="A@EXAMPLE")[0]["detail"] == {"filename": "a.pdf"}
    assert len(store.list_audit(workspace_id="w2", action="doc.delete")) == 1

    store.add_rate_event("1.2.3.4", "chat", now - 10)
    store.add_rate_event("1.2.3.4", "chat", now - 5)
    assert store.count_rate_events("1.2.3.4", "chat", now - 60) == 2
    assert store.oldest_rate_event("1.2.3.4", "chat", now - 60) == now - 10
    assert store.prune_rate_events(now - 7) == 1

    # prune_old_data: old trace + feedback + audit + usage removed
    store.add_message(store.ensure_session("s-old", title="old"), "user", "old question")
    store.save_trace({"id": "t-old", "session_id": "s-old", "name": "chat", "input": {}, "output": {},
                      "status": "ok", "started_at": 1.0, "duration_ms": 1.0, "meta": {}}, [
        {"key": "root", "name": "chat", "started_at": 1.0, "duration_ms": 1.0, "status": "ok"}])
    store.add_feedback("t-old", 1, "old")
    store.add_audit("u1", "a", "w1", "old.action")
    future = __import__("time").time() + 100
    removed = store.prune_old_data(trace_cutoff=2.0, audit_cutoff=future, usage_cutoff=future)
    assert removed == {"traces": 1, "feedback": 1, "audit": 3, "usage": 2}
    assert store.get_trace("t-old") is None and store.list_audit() == []


def test_ingestion_jobs_claim_retry_cancel_and_connectors(pg_store):
    store = pg_store
    job = store.create_ingest_job("j1", "d1", "w1", "u1", "a.txt", "txt", "/tmp/a", "hash1",
                                  options={"visibility": "private"})
    assert job["status"] == "queued" and job["options"] == {"visibility": "private"}
    store.create_ingest_job("j2", "d2", "w1", "u1", "b.txt", "txt", "/tmp/b", "hash2")
    claimed = store.claim_next_ingest_job()
    assert claimed["id"] == "j1" and claimed["status"] == "processing" and claimed["attempts"] == 1
    assert store.ingest_queue_counts() == {"queued": 1, "processing": 1}
    assert store.update_ingest_job("j1", stage="embedding", progress=0.5, result={"chunks": 3})["result"] == {"chunks": 3}
    assert store.cancel_ingest_job("j1")["cancel_requested"] == 1                    # running -> flag only
    assert store.cancel_ingest_job("j2")["status"] == "cancelled"                    # queued -> cancelled now
    assert store.update_ingest_job("j1", status="failed", error="bad")["status"] == "failed"
    assert store.requeue_stuck_ingest_jobs() == 0
    assert store.retry_ingest_job("j1")["status"] == "queued"
    assert store.list_ingest_jobs(active_only=True)[0]["id"] == "j1"
    assert store.delete_ingest_jobs_for_document("d1") == 1

    store.create_connector("c1", "w1", "u1", "Docs", "https://example.com", max_pages=5,
                           same_domain=True, schedule_minutes=60)
    store.upsert_connector_page("c1", "https://example.com/a", "d9", "h1", "Page A", 10.0)
    store.upsert_connector_page("c1", "https://example.com/a", "d9", "h2", "Page A2", 20.0)
    page = store.get_connector_page("c1", "https://example.com/a")
    assert page["content_hash"] == "h2" and page["last_seen"] == 20.0
    assert store.update_connector("c1", last_summary={"added": 1}, enabled=True)["last_summary"] == {"added": 1}
    assert [c["id"] for c in store.due_connectors(now=100.0)] == ["c1"]               # never synced -> due now
    store.update_connector("c1", next_sync_at=1_000_000.0)
    assert store.due_connectors(now=100.0) == []                                     # scheduled for later
    assert len(store.due_connectors(now=1_000_000.0)) == 1
    assert [p["url"] for p in store.list_connector_pages("c1")] == ["https://example.com/a"]
    assert store.delete_connector("c1") is True and store.get_connector("c1") is None


def test_app_chat_upload_and_admin_flow_on_postgres(pg_url):
    """The real FastAPI app with DATABASE_URL: auth, upload/ingestion job, chat
    trace/session persistence, admin stats/usage/audit all against PostgreSQL."""
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from backend.app import app
    from backend.routes.upload import documents_metadata
    from helpers import sign_in, upload_file

    _reset(pg_url)
    old_cwd = os.getcwd()
    folder = tempfile.mkdtemp(prefix="rag_pg_app_")
    os.chdir(folder)
    os.environ["DATABASE_URL"] = pg_url
    documents_metadata.clear()
    try:
        with patch.dict(os.environ, {"WEB_SEARCH_ENABLED": "false", "TOOLS_ENABLED": "false"}):
            with TestClient(app) as client:
                assert app.state.store.backend == "postgres"
                sign_in(client)
                response = upload_file(client, "notes.txt", b"The launch code for project Orion is BLUE-42.")
                assert response.status_code == 200
                with patch("backend.app.ask_llm", return_value="Mocked Gemini Response"):
                    data = client.post("/chat", json={"query": "What is the launch code for project Orion?"}).json()
                assert data["mode"] == "rag" and any(s["file"] == "notes.txt" for s in data["sources"])
                session = client.get(f"/sessions/{data['session_id']}").json()
                assert session["messages"][0]["content"] == "What is the launch code for project Orion?"
                trace = client.get(f"/admin/traces/{data['trace_id']}").json()
                assert trace["status"] == "ok" and trace["spans"]
                stats = client.get("/admin/stats").json()
                assert stats["traces"] >= 1
                usage = client.get("/admin/usage").json()
                assert usage["totals_today"]["requests"] >= 1
                audit = client.get("/admin/audit").json()
                assert any(e["action"] == "doc.upload" for e in audit["entries"])
                jobs = client.get("/upload/jobs").json()
                assert jobs[0]["status"] == "ready"
    finally:
        os.chdir(old_cwd)
        os.environ.pop("DATABASE_URL", None)
        documents_metadata.clear()
