# tests/test_web_tools.py - keyed search providers, freshness, page fetch, calculator + weather (Phase 1 · PR 5)
import pytest

from backend import tools, web_search


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = ""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def no_pages(monkeypatch):
    monkeypatch.setenv("WEB_FETCH_PAGES", "false")


def test_tavily_provider_maps_results_sends_key_and_freshness(monkeypatch):
    no_pages(monkeypatch)
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update(url=url, json=json, headers=headers)
        return FakeResponse({"results": [
            {"title": "Berlin weather", "url": "https://weather.test/berlin", "content": "12C and rainy"},
            {"title": "Bad", "url": "/relative", "content": "skip"},
        ]})

    monkeypatch.setenv("TAVILY_API_KEY", "tv-key")
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(web_search.requests, "post", fake_post)

    out = web_search.search("How is the weather in Berlin today?")
    assert out[0]["title"] == "Berlin weather" and out[0]["snippet"] == "12C and rainy"
    assert len(out) == 1                                   # relative URL dropped
    assert captured["url"] == web_search.TAVILY_URL
    assert captured["headers"]["Authorization"] == "Bearer tv-key"
    assert captured["json"]["time_range"] == "day"
    assert captured["json"]["query"] == "How is the weather in Berlin today?"
    assert web_search.last_search["provider"] == "tavily"
    assert web_search.last_search["freshness"] == "day"


def test_brave_provider_strips_html_and_maps_freshness(monkeypatch):
    no_pages(monkeypatch)
    captured = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured.update(url=url, params=params, headers=headers)
        return FakeResponse({"web": {"results": [
            {"title": "News <strong>today</strong>", "url": "https://news.test/a",
             "description": "Rain <b>likely</b> today"}]}})

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "brave-key")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(web_search.requests, "get", fake_get)

    out = web_search.search("latest news on the election")
    assert out[0]["title"] == "News today" and out[0]["snippet"] == "Rain likely today"
    assert captured["url"] == web_search.BRAVE_URL
    assert captured["headers"]["X-Subscription-Token"] == "brave-key"
    assert captured["params"]["freshness"] == "pw"
    assert web_search.last_search["provider"] == "brave"


def test_keyed_provider_failure_falls_back_to_ddgs(monkeypatch):
    no_pages(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setenv("TAVILY_API_KEY", "tv-key")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(web_search.requests, "post", boom)
    monkeypatch.setattr(web_search, "_search_ddgs", lambda q, k, f: [
        {"title": "DDG", "url": "https://ddg.test/1", "snippet": "fallback snippet"}])

    out = web_search.search("Explain photosynthesis")
    assert out[0]["url"] == "https://ddg.test/1"
    assert web_search.last_search["provider"] == "ddgs"
    assert any("tavily" in e for e in web_search.last_search["errors"])


def test_explicit_provider_preference_and_ddgs_timelimit(monkeypatch):
    no_pages(monkeypatch)
    captured = {}

    class FakeDDGS:
        def text(self, query, **kwargs):
            captured.update(kwargs)
            return [{"title": "T", "href": "https://ok.test/x", "body": "snippet"}]

    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "ddgs")
    out = web_search.search("weather in Berlin today")
    assert out[0]["url"] == "https://ok.test/x"
    assert captured.get("timelimit") == "d"
    assert web_search.last_search["provider"] == "ddgs"


def test_freshness_for_time_sensitive_questions():
    assert web_search.freshness_for("How is the weather in Berlin today?") == "day"
    assert web_search.freshness_for("latest news on the election") == "week"
    assert web_search.freshness_for("stock price this month") == "month"
    assert web_search.freshness_for("best films this year") == "year"
    assert web_search.freshness_for("What is the capital of France?") is None


def test_search_fetches_top_pages_and_keeps_snippet_on_fetch_failure(monkeypatch):
    monkeypatch.setenv("WEB_FETCH_PAGES", "true")
    monkeypatch.setenv("WEB_FETCH_PAGES_MAX", "2")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "ddgs")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setattr(web_search, "_search_ddgs", lambda q, k, f: [
        {"title": "A", "url": "https://a.test/1", "snippet": "old snippet A"},
        {"title": "B", "url": "https://b.test/2", "snippet": "old snippet B"},
        {"title": "C", "url": "https://c.test/3", "snippet": "old snippet C"},
    ])
    fetched = []

    def fake_fetch(url, timeout=6.0):
        fetched.append(url)
        if url.endswith("/2"):
            raise RuntimeError("timeout")
        body = "<html><body><h1>Page</h1><p>" + ("Real page content about river levels. " * 8) + "</p></body></html>"
        return {"url": url, "html": body, "content_type": "text/html"}

    monkeypatch.setattr("backend.connectors.fetch_page", fake_fetch)
    out = web_search.search("river levels")

    assert set(fetched) == {"https://a.test/1", "https://b.test/2"}   # only the top 2 pages
    assert out[0]["fetched"] is True and "Real page content about river levels." in out[0]["snippet"]
    assert len(out[0]["snippet"]) <= web_search.PAGE_CHARS
    assert out[1]["snippet"] == "old snippet B" and "fetched" not in out[1]
    assert out[2]["snippet"] == "old snippet C"                        # not fetched


# ---------- calculator ----------
@pytest.mark.parametrize("question,expected", [
    ("What is 2+2?", "2+2 = 4"),
    ("Calculate 23 * 47 + 1", "23*47+1 = 1082"),
    ("what is sqrt(16) + 2*3?", "sqrt(16)+2*3 = 10"),
    ("15% of 80", "15% of 80 = 12"),
    ("compute 2**10", "2**10 = 1024"),
])
def test_calculator_evaluates_arithmetic(question, expected):
    result = tools.try_calculate(question)
    assert result is not None and result["answer"] == expected


@pytest.mark.parametrize("question", [
    "What is the capital of France?",
    "What is the dose of ibuprofen 5 mg?",
    "What is 2+2 in binary?",
    "What is 2026?",
    "1/0",
    "What is the weather in Berlin today?",
])
def test_calculator_ignores_non_arithmetic_questions(question):
    assert tools.try_calculate(question) is None


# ---------- weather ----------
def test_weather_location_detection_and_formatting():
    assert tools.extract_location("What is the weather in Berlin today?") == "Berlin"
    assert tools.extract_location("weather in New York tomorrow?") == "New York"
    assert tools.is_weather_question("What is the weather in Berlin today?") is True
    assert tools.is_weather_question("What is the capital of France?") is False
    data = {
        "location": {"name": "Berlin", "country": "Germany", "latitude": 52.52, "longitude": 13.41},
        "forecast": {
            "current": {"temperature_2m": 12.4, "apparent_temperature": 10.1, "weather_code": 61,
                        "relative_humidity_2m": 78, "wind_speed_10m": 14.0},
            "daily": {"time": ["2026-12-17", "2026-12-18"], "weather_code": [61, 3],
                      "temperature_2m_max": [15, 9], "temperature_2m_min": [6, 4],
                      "precipitation_probability_max": [60, 20]},
        },
    }
    out = tools.format_weather(data)
    assert "Current weather in Berlin, Germany: 12.4°C, feels like 10.1°C, slight rain" in out["answer"]
    assert "Today in Berlin: slight rain, high 15°C / low 6°C, precipitation chance 60%." in out["answer"]
    assert "Tomorrow in Berlin: overcast, high 9°C / low 4°C, precipitation chance 20%." in out["answer"]
    assert out["url"] == tools.WEATHER_SOURCE_URL


# ---------- tools in the chat pipeline ----------
def test_calculator_tool_answers_without_llm_and_is_traced(client, mock_llm, monkeypatch):
    monkeypatch.setenv("TOOLS_ENABLED", "true")
    before = client.get("/metrics").text
    data = client.post("/chat", json={"query": "What is 12*12?"}).json()
    assert data["mode"] == "tool" and data["answer"] == "12*12 = 144"
    assert data["sources"] == []
    mock_llm.assert_not_called()

    trace = client.get(f"/admin/traces/{data['trace_id']}").json()
    assert "tool_calculator" in [s["name"] for s in trace["spans"]]
    assert trace["output"]["mode"] == "tool"
    after = client.get("/metrics").text

    def metric(text):
        return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines()
                   if l.startswith("rag_tool_calls_total{tool=\"calculator\""))

    assert metric(after) - metric(before) >= 1


def test_weather_tool_answers_from_open_meteo_without_llm(client, mock_llm, monkeypatch):
    monkeypatch.setenv("TOOLS_ENABLED", "true")
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    from backend import connectors

    monkeypatch.setattr(web_search, "search", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("web search must not run when the weather tool answers")))

    def fake_fetch(place, days=2):
        assert place == "Berlin"
        return {
            "location": {"name": "Berlin", "country": "Germany", "latitude": 52.52, "longitude": 13.41},
            "forecast": {
                "current": {"temperature_2m": 12.4, "apparent_temperature": 10.1, "weather_code": 61,
                            "relative_humidity_2m": 78, "wind_speed_10m": 14.0},
                "daily": {"time": ["2026-12-17", "2026-12-18"], "weather_code": [61, 3],
                          "temperature_2m_max": [15, 9], "temperature_2m_min": [6, 4],
                          "precipitation_probability_max": [60, 20]},
            },
        }

    monkeypatch.setattr(tools, "fetch_weather", fake_fetch)
    data = client.post("/chat", json={"query": "What is the weather in Berlin today?"}).json()
    assert data["mode"] == "tool"
    assert "Current weather in Berlin, Germany: 12.4°C" in data["answer"]
    assert "Today in Berlin: slight rain, high 15°C / low 6°C" in data["answer"]
    assert data["sources"][0]["url"] == tools.WEATHER_SOURCE_URL
    assert data["sources"][0]["doc_id"] == "tool"
    mock_llm.assert_not_called()

    trace = client.get(f"/admin/traces/{data['trace_id']}").json()
    assert "tool_weather" in [s["name"] for s in trace["spans"]]
    assert "web_search" not in [s["name"] for s in trace["spans"]]


def test_tools_disabled_falls_back_to_the_normal_pipeline(client, mock_llm, monkeypatch):
    monkeypatch.delenv("TOOLS_ENABLED", raising=False)      # conftest sets false; keep it explicit
    monkeypatch.setenv("TOOLS_ENABLED", "false")

    calc = client.post("/chat", json={"query": "What is 12*12?"}).json()
    assert calc["mode"] == "general" and mock_llm.call_count == 1
    weather = client.post("/chat", json={"query": "What is the weather in Berlin today?"}).json()
    assert weather["mode"] == "general" and mock_llm.call_count == 2


def test_weather_tool_falls_back_when_lookup_fails(client, mock_llm, monkeypatch):
    monkeypatch.setenv("TOOLS_ENABLED", "true")

    def broken(place, days=2):
        raise ConnectionError("offline")

    monkeypatch.setattr(tools, "fetch_weather", broken)
    data = client.post("/chat", json={"query": "What is the weather in Berlin today?"}).json()
    assert data["mode"] == "general"                  # web search disabled in tests -> normal LLM path
    mock_llm.assert_called_once()
    trace = client.get(f"/admin/traces/{data['trace_id']}").json()
    weather_span = next(s for s in trace["spans"] if s["name"] == "tool_weather")
    assert weather_span["output"]["ok"] is False
