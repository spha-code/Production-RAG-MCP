# tests/test_web_search.py - provider-agnostic duckduckgo search for general questions
import io

from backend import web_search
from backend.gemini_llm import WEB_RULES, build_prompt


def upload(client, name, text):
    from helpers import wait_upload
    r = client.post("/upload/", files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
                    data={"chunk_size": 500, "chunk_overlap": 50})
    assert r.status_code == 200
    wait_upload(client, r)
    return r.json()["document_id"]


RESULTS = [
    {"title": "Berlin weather", "url": "https://weather.example/berlin",
     "snippet": "Berlin is 12 degrees and rainy today."},
    {"title": "Forecast", "url": "https://forecast.example/berlin",
     "snippet": "Rain expected all afternoon."},
]


def test_search_normalizes_ddgs_results(monkeypatch):
    class FakeDDGS:
        def text(self, query, **kwargs):
            assert query == "weather Berlin"
            return [{"title": "T", "href": "https://x.test", "body": "b" * 900},
                    {"title": "Wrapper", "href": "/go/v1/relative-token", "body": "not citable"},
                    {"title": "", "href": "", "body": "skip me"},
                    {"title": "No body", "href": "https://y.test"}]

    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)
    out = web_search.search("weather Berlin")
    assert [r["url"] for r in out] == ["https://x.test", "https://y.test"]
    assert out[0]["title"] == "T" and len(out[0]["snippet"]) == web_search.SNIPPET_CHARS


def test_search_retries_with_bing_when_only_relative_links_come_back(monkeypatch):
    calls = []

    class FakeDDGS:
        def text(self, query, **kwargs):
            calls.append(kwargs.get("backend"))
            if not kwargs.get("backend"):
                return [{"title": "Wrapped", "href": "/go/v1/abc", "body": "snippet"}]
            return [{"title": "Bing result", "href": "https://real.example/page", "body": "snippet"}]

    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)
    out = web_search.search("weather Berlin")
    assert calls == [None, "bing"]
    assert out[0]["url"] == "https://real.example/page"


def test_search_returns_empty_list_when_ddgs_fails(monkeypatch):
    class BrokenDDGS:
        def text(self, query, **kwargs):
            raise RuntimeError("rate limited")

    monkeypatch.setattr("ddgs.DDGS", BrokenDDGS)
    assert web_search.search("anything") == []


def test_should_search_skips_greetings_and_arithmetic():
    assert not web_search.should_search("hello")
    assert not web_search.should_search("thanks!")
    assert not web_search.should_search("2+2")
    assert web_search.should_search("How is the weather in Berlin today?")


def test_web_prompt_treats_snippets_as_context():
    prompt, rag = build_prompt("What is the weather in Berlin?",
                               ["Berlin is 12 degrees and rainy."],
                               labels=["Berlin weather — https://weather.example/berlin"], web=True)
    assert rag
    assert WEB_RULES in prompt
    assert "web search results" in prompt
    assert "[1] Berlin weather — https://weather.example/berlin\nBerlin is 12 degrees" in prompt


def test_general_question_uses_web_search_as_numbered_context(client, mock_llm, monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    calls = []
    monkeypatch.setattr(web_search, "search",
                        lambda q, k=web_search.MAX_RESULTS: calls.append(q) or RESULTS)

    data = client.post("/chat", json={"query": "How is the weather in Berlin today?"}).json()

    assert calls == ["How is the weather in Berlin today?"]
    assert data["mode"] == "web"
    assert [s["url"] for s in data["sources"]] == [r["url"] for r in RESULTS]
    assert data["sources"][0]["file"] == "Berlin weather"

    # The search snippets go into the prompt as numbered context, independent of
    # the LLM provider behind ask_llm.
    args, kwargs = mock_llm.call_args
    assert args[1] == [r["snippet"] for r in RESULTS]
    assert kwargs["web"] is True
    assert "https://weather.example/berlin" in kwargs["labels"][0]

    trace = client.app.state.store.get_trace(data["trace_id"])
    ws = next(s for s in trace["spans"] if s["name"] == "web_search")
    assert ws["output"]["count"] == 2
    prompt_span = next(s for s in trace["spans"] if s["name"] == "build_prompt")
    assert "web search results" in prompt_span["output"]["system_prompt"]


def test_web_search_flag_off_answers_general_mode(client, mock_llm, monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "false")

    def boom(*a, **k):
        raise AssertionError("web search must not run when disabled")

    monkeypatch.setattr(web_search, "search", boom)
    data = client.post("/chat", json={"query": "How is the weather in Berlin today?"}).json()
    assert data["mode"] == "general"
    assert data["sources"] == []
    assert mock_llm.call_args.kwargs["web"] is False


def test_document_questions_do_not_use_web_search(client, mock_llm, monkeypatch):
    upload(client, "crestor.txt", "Rosuvastatin (Crestor) adult dose is 5 to 40 mg once daily.")
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")

    def boom(*a, **k):
        raise AssertionError("web search must not run when documents answer")

    monkeypatch.setattr(web_search, "search", boom)
    data = client.post("/chat", json={"query": "What is the adult dose of rosuvastatin?"}).json()
    assert data["mode"] == "rag"


def test_followup_with_failed_rewrite_anchors_the_web_query(client, mock_llm, monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    calls = []
    monkeypatch.setattr(web_search, "search",
                        lambda q, k=web_search.MAX_RESULTS: calls.append(q) or RESULTS)
    first = client.post("/chat", json={"query": "How is the weather in Berlin today?"}).json()
    client.post("/chat", json={"query": "And what about tomorrow?",
                               "session_id": first["session_id"]})
    assert calls[0] == "How is the weather in Berlin today?"
    # rewrite_query is mocked to return the fragment unchanged: the web query
    # falls back to the previous turn instead of searching "And what about tomorrow?"
    assert calls[1] == "How is the weather in Berlin today? And what about tomorrow?"


def test_web_answers_are_not_cached(client, mock_llm, monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    monkeypatch.setattr(web_search, "search", lambda q, k=web_search.MAX_RESULTS: RESULTS)
    first = client.post("/chat", json={"query": "How is the weather in Berlin today?"}).json()
    second = client.post("/chat", json={"query": "How is the weather in Berlin today?"}).json()
    assert first["mode"] == second["mode"] == "web"
    assert second["cached"] is False
    assert mock_llm.call_count == 2
