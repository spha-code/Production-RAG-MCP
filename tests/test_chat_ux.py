# tests/test_chat_ux.py - chat history, rename/delete, regenerate/edit, stop, share links (Phase 1 · PR 4)
import sys

from helpers import OWNER, sign_in
import backend.app  # noqa: F401  (module lookup below)

app_module = sys.modules["backend.app"]


def chat(client, query, **extra):
    r = client.post("/chat", json={"query": query, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_session_history_listing_and_message_metadata(client, mock_llm):
    first = chat(client, "What is the water cycle?")
    second = chat(client, "Hello there friend", session_id=first["session_id"])
    assert second["session_id"] == first["session_id"]

    sessions = client.get("/sessions").json()
    assert len(sessions) == 1
    s = sessions[0]
    assert s["id"] == first["session_id"]
    assert s["title"] == "What is the water cycle?"
    assert s["messages"] == 4
    assert s["workspace_id"] == "default"

    detail = client.get(f"/sessions/{first['session_id']}").json()
    msgs = detail["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[1]["mode"] == "general" and msgs[1]["sources"] == []
    assert msgs[1]["cached"] is False and msgs[1]["stopped"] is False
    assert "trace_id" in msgs[1]

    # a second account gets its own (empty) history and cannot read the first one
    client.post("/auth/logout")
    sign_in(client, email="second@example.com", password="second-pass-1", name="Second")
    assert client.get("/sessions").json() == []
    assert client.get(f"/sessions/{first['session_id']}").status_code == 404


def test_session_rename_and_delete_are_owner_only(client, mock_llm):
    sid = chat(client, "Hello there friend")["session_id"]

    r = client.patch(f"/sessions/{sid}", json={"title": "Greeting chat"})
    assert r.status_code == 200 and r.json()["title"] == "Greeting chat"
    assert client.get("/sessions").json()[0]["title"] == "Greeting chat"
    assert client.patch(f"/sessions/{sid}", json={"title": "   "}).status_code == 400
    assert client.patch(f"/sessions/{sid}", json={"title": "x" * 200}).json()["title"] == "x" * 80

    client.post("/auth/logout")
    sign_in(client, email="second@example.com", password="second-pass-1", name="Second")
    assert client.patch(f"/sessions/{sid}", json={"title": "hacked"}).status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 404

    client.post("/auth/logout")
    sign_in(client)
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.get("/sessions").json() == []
    assert "session.delete" in [e["action"] for e in client.get("/admin/audit").json()["entries"]]


def test_share_link_is_read_only_public_and_revocable(client, mock_llm):
    first = chat(client, "What is the capital of France?")
    sid = first["session_id"]
    r = client.post(f"/sessions/{sid}/share")
    assert r.status_code == 200
    data = r.json()
    token = data["token"]
    assert data["path"] == f"/shared.html?t={token}"
    # creating again returns the same token
    assert client.post(f"/sessions/{sid}/share").json()["token"] == token

    # another account cannot share/revoke someone else's conversation
    client.post("/auth/logout")
    sign_in(client, email="second@example.com", password="second-pass-1", name="Second")
    assert client.post(f"/sessions/{sid}/share").status_code == 404
    assert client.delete(f"/sessions/{sid}/share").status_code == 404
    client.post("/auth/logout")

    # public read-only view works without signing in
    view = client.get(f"/shared/{token}")
    assert view.status_code == 200
    assert "no-store" in view.headers.get("cache-control", "")
    body = view.json()
    assert body["title"] == "What is the capital of France?"
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["messages"][1]["mode"] == "general"
    for hidden_key in ("user_id", "workspace_id", "trace_id"):
        assert hidden_key not in body
        assert all(hidden_key not in m for m in body["messages"])
    assert client.get("/shared/not-a-real-token").status_code == 404

    # revoke
    assert client.post("/auth/login", json={"email": OWNER["email"], "password": OWNER["password"]}).status_code == 200
    assert client.delete(f"/sessions/{sid}/share").status_code == 200
    assert client.get(f"/shared/{token}").status_code == 404


def test_regenerate_and_edit_replace_the_last_exchange(client, mock_llm):
    mock_llm.side_effect = ["First answer", "Regenerated answer", "Edited answer"]
    first = chat(client, "Original question")
    sid = first["session_id"]
    assert first["answer"] == "First answer"

    again = chat(client, "Original question", session_id=sid, regenerate=True)
    assert again["answer"] == "Regenerated answer"
    msgs = client.get(f"/sessions/{sid}").json()["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "Original question"), ("assistant", "Regenerated answer")]
    assert mock_llm.call_count == 2

    edited = chat(client, "Edited question", session_id=sid, regenerate=True)
    assert edited["answer"] == "Edited answer"
    msgs = client.get(f"/sessions/{sid}").json()["messages"]
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "Edited question"), ("assistant", "Edited answer")]


def test_stopped_stream_saves_partial_answer_and_is_not_cached(client, mock_llm, monkeypatch):
    state = {"stop": False, "tokens": []}

    def fake_stream(query, chunks=None, **kwargs):
        yield "Part one "
        yield "part two "
        yield "part three"

    def on_token(piece):
        state["tokens"].append(piece)
        state["stop"] = True                # simulate the client stopping after the first token

    class StopFlag:
        def is_set(self):
            return state["stop"]

    monkeypatch.setattr("backend.app.stream_llm", fake_stream)
    store = client.app.state.store
    actor = store.get_user_by_email(OWNER["email"])
    req = app_module.ChatRequest(query="Tell me a long story about rivers")
    resp = app_module.run_chat(req, actor, "default", "owner", None,
                               on_token=on_token, stop_event=StopFlag())

    assert resp.stopped is True
    assert resp.answer.startswith("Part one")
    assert "(generation stopped)" in resp.answer
    assert "part two" not in resp.answer
    assert state["tokens"] == ["Part one "]

    detail = client.get(f"/sessions/{resp.session_id}").json()
    assistant = [m for m in detail["messages"] if m["role"] == "assistant"][0]
    assert assistant["stopped"] is True and "(generation stopped)" in assistant["content"]
    trace = client.get(f"/admin/traces/{resp.trace_id}").json()
    assert trace["output"]["stopped"] is True

    # the partial answer was not cached: asking again calls the model (mock)
    before = mock_llm.call_count
    second = chat(client, "Tell me a long story about rivers")
    assert second["cached"] is False
    assert mock_llm.call_count == before + 1
