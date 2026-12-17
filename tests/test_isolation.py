# tests/test_isolation.py - workspace isolation, document ACLs and auth enforcement (Phase 0 · PR 2)
import io
import sqlite3

from helpers import sign_in, wait_upload


def upload(client, name, text, **data):
    response = client.post("/upload/", files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
                           data={"chunk_size": 500, "chunk_overlap": 50, **data})
    wait_upload(client, response)
    return response


def as_user(client, email, password, name="User"):
    """Switch the TestClient to another account (logs out of the current one)."""
    client.post("/auth/logout")
    return sign_in(client, email=email, password=password, name=name)


def test_anonymous_calls_are_rejected(anon_client, mock_llm):
    assert anon_client.post("/chat", json={"query": "hello"}).status_code == 401
    assert anon_client.post("/chat/stream", json={"query": "hello"}).status_code == 401
    assert anon_client.post("/search", json={"query": "hello"}).status_code == 401
    assert anon_client.get("/upload/documents").status_code == 401
    assert anon_client.get("/agents").status_code == 401
    assert anon_client.post("/upload/", files={"file": ("a.txt", io.BytesIO(b"x"), "text/plain")}).status_code == 401
    assert anon_client.get("/sessions/whatever").status_code == 401
    assert anon_client.post("/feedback", json={"trace_id": "x", "rating": 1}).status_code == 401
    mock_llm.assert_not_called()


def test_second_user_cannot_see_first_users_documents_or_cache(client, mock_llm):
    assert upload(client, "crestor.txt", "Rosuvastatin (Crestor) adult dose is 5 to 40 mg once daily.").status_code == 200
    first = client.post("/chat", json={"query": "What is the adult dose of rosuvastatin?"}).json()
    assert first["mode"] == "rag" and first["sources"]
    assert client.post("/chat", json={"query": "What is the adult dose of rosuvastatin?"}).json()["cached"] is True
    calls_after_first = mock_llm.call_count

    as_user(client, "second@example.com", "second-pass-1", "Second")
    assert client.get("/upload/documents").json() == {"total_documents": 0, "documents": []}
    assert client.post("/search", json={"query": "rosuvastatin dose"}).json() == []

    data = client.post("/chat", json={"query": "What is the adult dose of rosuvastatin?"}).json()
    assert data["mode"] == "general"           # no document and no cache entry from the other workspace
    assert data["sources"] == [] and data["cached"] is False
    assert mock_llm.call_count == calls_after_first + 1

    # the other user's session, trace and admin API are out of reach
    assert client.get(f"/sessions/{first['session_id']}").status_code == 404
    assert client.post("/feedback", json={"trace_id": first["trace_id"], "rating": 1}).status_code == 404
    assert client.get("/admin/sessions").status_code == 403


def test_second_user_answers_from_their_own_workspace_documents(client, mock_llm):
    as_user(client, "second@example.com", "second-pass-1", "Second")
    assert upload(client, "notes.txt", "The launch code for project Orion is BLUE-42.").status_code == 200
    data = client.post("/chat", json={"query": "What is the launch code for project Orion?"}).json()
    assert data["mode"] == "rag"
    assert any(s["file"] == "notes.txt" for s in data["sources"])

    # the first owner (default workspace) does not see the second user's document
    as_user(client, "owner@test.local", "owner-test-pass", "Test Owner")
    assert client.get("/upload/documents").json()["total_documents"] == 0
    assert client.post("/search", json={"query": "launch code project Orion"}).json() == []


def test_sessions_and_continuations_are_owner_only(client, mock_llm):
    first = client.post("/chat", json={"query": "Hello there friend"}).json()
    sid = first["session_id"]

    as_user(client, "second@example.com", "second-pass-1", "Second")
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.post("/chat", json={"query": "follow up", "session_id": sid}).status_code == 404

    own = client.post("/chat", json={"query": "Hello there friend"}).json()
    assert own["session_id"] != sid
    assert client.get(f"/sessions/{own['session_id']}").status_code == 200


def test_private_documents_are_only_visible_to_uploader_and_admins(client, mock_llm):
    client.post("/admin/users", json={"email": "editor@example.com", "password": "editor-pass-1",
                                      "name": "Editor", "workspace_id": "default", "role": "editor"})
    client.post("/admin/users", json={"email": "viewer@example.com", "password": "viewer-pass-1",
                                      "name": "Viewer", "workspace_id": "default", "role": "viewer"})

    as_user(client, "editor@example.com", "editor-pass-1", "Editor")
    r = upload(client, "secret.txt", "The vault password rotation date is 14 March 2027.", visibility="private")
    assert r.status_code == 200
    doc_id = r.json()["document_id"]
    assert upload(client, "public.txt", "Office hours are 9 to 17 on weekdays.").status_code == 200
    assert len(client.get("/upload/documents").json()["documents"]) == 2
    assert client.post("/search", json={"query": "vault password rotation date"}).json()

    # a viewer in the same workspace cannot see, search, read or delete the private doc
    as_user(client, "viewer@example.com", "viewer-pass-1", "Viewer")
    names = [d["filename"] for d in client.get("/upload/documents").json()["documents"]]
    assert names == ["public.txt"]
    assert client.post("/search", json={"query": "vault password rotation date"}).json() == []
    assert client.get(f"/upload/documents/{doc_id}/text").status_code == 404
    assert client.delete(f"/upload/documents/{doc_id}").status_code == 404
    data = client.post("/chat", json={"query": "What is the vault password rotation date?"}).json()
    assert data["mode"] == "general" and data["sources"] == []
    assert upload(client, "nope.txt", "something").status_code == 403      # viewers cannot upload

    # the workspace owner (platform admin) can see the private document
    as_user(client, "owner@test.local", "owner-test-pass", "Test Owner")
    assert any(d["document_id"] == doc_id for d in client.get("/upload/documents").json()["documents"])
    assert client.get(f"/upload/documents/{doc_id}/text").status_code == 200


def test_workspace_switching_requires_membership_and_scopes_data(client, mock_llm):
    team = client.post("/admin/workspaces", json={"name": "Team B"}).json()
    assert upload(client, "b.txt", "Team B handbook: the offsite is in Lisbon.", workspace_id=team["id"]).status_code == 200

    # the default workspace listing does not show Team B's document
    assert client.get("/upload/documents").json()["total_documents"] == 0
    assert client.get(f"/upload/documents?workspace_id={team['id']}").json()["total_documents"] == 1
    data = client.post("/chat", json={"query": "Where is the offsite in Team B?",
                                      "workspace_id": team["id"]}).json()
    assert data["mode"] == "rag" and data["sources"][0]["file"] == "b.txt"

    as_user(client, "second@example.com", "second-pass-1", "Second")
    assert client.get(f"/upload/documents?workspace_id={team['id']}").status_code == 403
    assert client.post("/chat", json={"query": "hi there friend", "workspace_id": team["id"]}).status_code == 403


def test_admin_key_actor_works_for_scripts_in_the_default_workspace(client, mock_llm, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "machine-key")
    upload(client, "doc.txt", "The quarterly revenue was 42 million euros.")
    client.post("/auth/logout")
    headers = {"X-Admin-Key": "machine-key"}
    assert client.post("/search", json={"query": "quarterly revenue"}, headers=headers).json()[0]["file"] == "doc.txt"
    data = client.post("/chat", json={"query": "What was the quarterly revenue?"}, headers=headers).json()
    assert data["mode"] == "rag"
    assert client.get("/upload/documents", headers=headers).json()["total_documents"] == 1

    # a second user's workspace stays out of reach for the machine key
    as_user(client, "second@example.com", "second-pass-1", "Second")
    upload(client, "private-notes.txt", "The launch code is BLUE-42.")
    client.post("/auth/logout")
    assert client.post("/search", json={"query": "launch code BLUE-42"}, headers=headers).json() == []


def test_old_database_gets_workspace_columns(tmp_path):
    from backend.store import Store

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, agent TEXT, created_at REAL, updated_at REAL);
        CREATE TABLE traces (id TEXT PRIMARY KEY, session_id TEXT, name TEXT, input TEXT, output TEXT,
                             status TEXT, error TEXT, started_at REAL, duration_ms REAL, meta TEXT);
        INSERT INTO sessions VALUES ('old-session', 'Old title', 'general', 1, 1);
        INSERT INTO traces (id, session_id, name, status, started_at, duration_ms)
            VALUES ('old-trace', 'old-session', 'chat', 'ok', 1, 500);
    """)
    con.commit()
    con.close()

    store = Store(str(db))
    try:
        assert store.list_sessions()[0]["workspace_id"] == "default"
        assert store.get_trace("old-trace")["workspace_id"] == "default"
        assert store.list_sessions(workspace_id="default")[0]["id"] == "old-session"
        assert store.list_sessions(workspace_id="other") == []
        assert store.list_traces(workspace_id="default")[0]["id"] == "old-trace"
    finally:
        store.close()
