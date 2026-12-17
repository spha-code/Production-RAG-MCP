# tests/test_sessions_agents.py - sessions, traces, admin API, feedback, agents
import io
import json

import pytest

ADMIN = {"X-Admin-Key": "test-admin-key"}


@pytest.fixture
def admin_key(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")


def upload(client, name, text):
    from helpers import wait_upload
    r = client.post("/upload/", files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
                    data={"chunk_size": 500, "chunk_overlap": 50})
    assert r.status_code == 200
    _, job = wait_upload(client, r)
    assert job and job["status"] == "ready", job
    return r.json()["document_id"]


def corpus(client):
    upload(client, "crestor-label.txt", "Rosuvastatin (Crestor) adult dose is 5 to 40 mg once daily. "
                                        "In severe renal impairment do not exceed 10 mg of rosuvastatin.")
    upload(client, "dash-diet.txt", "The DASH eating plan lowers blood pressure with fruits, vegetables "
                                    "and 1,500 to 2,300 mg of sodium per day.")


# ---------- sessions ----------
def test_chat_creates_a_session_and_returns_ids(client, mock_llm):
    data = client.post("/chat", json={"query": "What is the capital of France?"}).json()
    assert data["session_id"] and data["trace_id"]

    session = client.get(f"/sessions/{data['session_id']}").json()
    assert [m["role"] for m in session["messages"]] == ["user", "assistant"]
    assert session["messages"][1]["trace_id"] == data["trace_id"]


def test_follow_up_gets_history_and_is_rewritten(client, mock_llm, monkeypatch):
    corpus(client)
    monkeypatch.setattr("backend.app.rewrite_query",
                        lambda history, q: "What is the rosuvastatin dose for children?")
    sid = client.post("/chat", json={"query": "What is the rosuvastatin dose for adults?",
                                     "use_cache": False}).json()["session_id"]
    data = client.post("/chat", json={"query": "and for children?", "session_id": sid,
                                      "use_cache": False}).json()

    assert data["rewritten_query"] == "What is the rosuvastatin dose for children?"
    history = mock_llm.call_args.kwargs["history"]
    assert history == [{"user": "What is the rosuvastatin dose for adults?", "bot": "Mocked Gemini Response"}]


# ---------- traces ----------
def test_every_answer_has_a_trace_with_its_steps(client, mock_llm, admin_key):
    corpus(client)
    data = client.post("/chat", json={"query": "rosuvastatin dose in renal impairment", "use_cache": False}).json()
    trace = client.get(f"/admin/traces/{data['trace_id']}", headers=ADMIN).json()

    names = [s["name"] for s in trace["spans"]]
    for step in ("load_history", "embed_query", "route", "retrieve", "vector_search",
                 "keyword_search", "rrf_merge", "rerank", "build_prompt", "llm"):
        assert step in names, step
    assert trace["status"] == "ok" and trace["duration_ms"] > 0
    prompt = next(s for s in trace["spans"] if s["name"] == "build_prompt")["output"]["system_prompt"]
    assert "[1] crestor-label.txt" in prompt
    route = next(s for s in trace["spans"] if s["name"] == "route")
    assert route["output"]["agent"] == "cardio-pharma"
    # nested: vector_search belongs to a retrieve span
    by_id = {s["id"]: s for s in trace["spans"]}
    vector = next(s for s in trace["spans"] if s["name"] == "vector_search")
    assert by_id[vector["parent_id"]]["name"] == "retrieve"


def test_an_error_is_recorded_in_the_trace(client, mock_llm, admin_key):
    mock_llm.side_effect = RuntimeError("model exploded")
    corpus(client)
    data = client.post("/chat", json={"query": "rosuvastatin dose", "use_cache": False}).json()
    assert data["mode"] == "error"
    trace = client.get(f"/admin/traces/{data['trace_id']}", headers=ADMIN).json()
    assert trace["status"] == "error" and "model exploded" in trace["error"]
    assert client.get("/admin/traces?status=error", headers=ADMIN).json()[0]["id"] == data["trace_id"]


# ---------- admin ----------
def test_admin_is_off_without_a_key_and_rejects_a_wrong_one(anon_client, monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    assert anon_client.get("/admin/sessions").status_code == 503
    monkeypatch.setenv("ADMIN_API_KEY", "right")
    assert anon_client.get("/admin/sessions", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert anon_client.get("/admin/sessions").status_code == 401
    assert anon_client.get("/admin/sessions", headers={"X-Admin-Key": "right"}).status_code == 200


def test_admin_lists_exports_and_deletes_sessions(client, mock_llm, admin_key):
    sid = client.post("/chat", json={"query": "Hello there, how are you?"}).json()["session_id"]

    sessions = client.get("/admin/sessions", headers=ADMIN).json()
    assert sessions[0]["id"] == sid and sessions[0]["messages"] == 2
    detail = client.get(f"/admin/sessions/{sid}", headers=ADMIN).json()
    assert len(detail["traces"]) == 1
    export = client.get(f"/admin/sessions/{sid}/export", headers=ADMIN)
    assert export.json()["traces"][0]["spans"]
    assert client.get("/admin/stats", headers=ADMIN).json()["sessions"] == 1

    assert client.delete(f"/admin/sessions/{sid}", headers=ADMIN).status_code == 200
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.get("/admin/traces", headers=ADMIN).json() == []


def test_feedback_is_attached_to_the_trace(client, mock_llm, admin_key):
    tid = client.post("/chat", json={"query": "Hello there, how are you?"}).json()["trace_id"]
    assert client.post("/feedback", json={"trace_id": tid, "rating": -1, "comment": "wrong"}).json() == {"ok": True}
    assert client.post("/feedback", json={"trace_id": tid, "rating": 5}).status_code == 400
    assert client.post("/feedback", json={"trace_id": "nope", "rating": 1}).status_code == 404
    assert client.get(f"/admin/traces/{tid}", headers=ADMIN).json()["feedback"][0]["comment"] == "wrong"


def test_sessions_interrupted_before_a_message_are_pruned(client, mock_llm):
    """A restart mid-request can leave a session with no turns; it is not a conversation."""
    from backend.app import app

    store = app.state.store
    store.ensure_session("ghost-session", title="never answered")
    assert any(s["id"] == "ghost-session" for s in store.list_sessions())

    sid = client.post("/chat", json={"query": "Hello there, how are you?"}).json()["session_id"]
    assert store.prune_empty_sessions() == 1
    assert not any(s["id"] == "ghost-session" for s in store.list_sessions())
    assert any(s["id"] == sid for s in store.list_sessions())   # the real session survives


# ---------- agents ----------
def test_router_sends_questions_to_the_right_specialist(client, mock_llm):
    corpus(client)
    statin = client.post("/chat", json={"query": "maximum rosuvastatin dose", "use_cache": False}).json()
    bp = client.post("/chat", json={"query": "how much sodium on the DASH eating plan", "use_cache": False}).json()
    assert statin["agent"] == "cardio-pharma"
    assert bp["agent"] == "hypertension-lifestyle"
    assert "specialised in lipid disorders" in mock_llm.call_args_list[0].kwargs["instructions"]


def test_a_forced_agent_only_searches_its_own_documents(client, mock_llm):
    corpus(client)
    hits = client.post("/search", json={"query": "rosuvastatin dose", "agent": "hypertension-lifestyle"}).json()
    assert all(h["file"] == "dash-diet.txt" for h in hits)
    assert client.post("/chat", json={"query": "x", "agent": "nope"}).status_code == 400


def test_agents_endpoint_and_admin_reassignment(client, mock_llm, admin_key):
    corpus(client)
    agents = {a["id"]: a for a in client.get("/agents").json()}
    assert agents["cardio-pharma"]["documents"] == 1 and agents["general"]["documents"] == 2

    doc = next(d for d in client.get("/admin/documents", headers=ADMIN).json() if d["filename"] == "dash-diet.txt")
    assert doc["agent"] == "hypertension-lifestyle"
    r = client.put(f"/admin/documents/{doc['document_id']}/agent", json={"agent": "cardio-pharma"}, headers=ADMIN)
    assert r.json()["agent"] == "cardio-pharma"
    assert {a["id"]: a for a in client.get("/agents").json()}["cardio-pharma"]["documents"] == 2


def test_answers_cite_numbered_sources_with_pages(client, mock_llm):
    corpus(client)
    data = client.post("/chat", json={"query": "rosuvastatin dose renal impairment", "use_cache": False}).json()
    assert data["sources"][0]["n"] == 1
    assert mock_llm.call_args.kwargs["labels"][0].startswith("crestor-label.txt")


# ---------- streaming ----------
def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_chat_stream_sends_tokens_then_the_full_reply(client, mock_llm, admin_key):
    corpus(client)
    r = client.post("/chat/stream", json={"query": "rosuvastatin dose", "use_cache": False})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)

    tokens = [d for kind, d in events if kind == "token"]
    kind, done = events[-1]
    assert tokens == ["Mocked ", "Gemini ", "Response"]
    assert kind == "done" and done["answer"] == "Mocked Gemini Response"
    assert done["agent"] == "cardio-pharma" and done["sources"][0]["n"] == 1

    trace = client.get(f"/admin/traces/{done['trace_id']}", headers=ADMIN).json()
    llm = next(s for s in trace["spans"] if s["name"] == "llm")
    assert llm["output"]["streamed"] is True
    session = client.get(f"/sessions/{done['session_id']}").json()
    assert session["messages"][-1]["content"] == "Mocked Gemini Response"


def test_chat_stream_validates_like_chat(client, mock_llm):
    assert client.post("/chat/stream", json={"query": "  "}).status_code == 400
    assert client.post("/chat/stream", json={"query": "hi", "agent": "nope"}).status_code == 400
