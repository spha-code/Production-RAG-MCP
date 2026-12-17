# tests/test_observability.py - Prometheus metrics, health queue info, Sentry hook (Phase 1 · PR 3)
import io
import sys
import types

import pytest

from helpers import upload_file, wait_for_job, wait_upload
from backend import connectors, metrics


def metric_value(text, name, contains=""):
    """Sum all sample lines whose metric name is exactly `name` (and match `contains`)."""
    total, found = 0.0, False
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        if line.split("{", 1)[0].split(" ", 1)[0] != name:
            continue
        parts = [contains] if isinstance(contains, str) else list(contains or [])
        if any(part not in line for part in parts):
            continue
        total += float(line.rsplit(" ", 1)[1])
        found = True
    return total if found else 0.0


def scrape(client, **kw):
    r = client.get("/metrics", **kw)
    assert r.status_code == 200, r.text
    return r.text


def fake_llm_tokens(mock_llm, model="gemini-flash-lite-latest", tokens_in=1000, tokens_out=500):
    from backend import gemini_llm

    def fake(*a, **k):
        gemini_llm.last_usage.update(input_tokens=tokens_in, output_tokens=tokens_out)
        gemini_llm.last_call.update(model=model, provider="gemini")
        return "Mocked Gemini Response"

    mock_llm.side_effect = fake


# ---------- endpoint protection ----------
def test_metrics_endpoint_requires_admin_unless_public(anon_client, monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    monkeypatch.delenv("METRICS_PUBLIC", raising=False)
    assert anon_client.get("/metrics").status_code == 401
    assert anon_client.get("/metrics", headers={"X-Admin-Key": "x"}).status_code == 401

    monkeypatch.setenv("ADMIN_API_KEY", "metrics-key")
    assert anon_client.get("/metrics").status_code == 401
    assert anon_client.get("/metrics", headers={"X-Admin-Key": "wrong"}).status_code == 401
    text = scrape(anon_client, headers={"X-Admin-Key": "metrics-key"})
    assert "rag_http_requests_total" in text and "# HELP" in text

    monkeypatch.setenv("METRICS_PUBLIC", "true")
    assert anon_client.get("/metrics").status_code == 200


def test_platform_admin_session_can_scrape_metrics(client):
    text = scrape(client)
    assert "rag_chat_requests_total" in text and "rag_ingest_jobs_total" in text


# ---------- HTTP + chat + tokens/cost ----------
def test_http_and_chat_metrics_are_recorded(client, mock_llm):
    before = scrape(client)
    data = client.post("/chat", json={"query": "Hello there friend"}).json()
    client.get(f"/sessions/{data['session_id']}")
    after = scrape(client)

    assert metric_value(after, "rag_chat_requests_total", 'mode="general"') - \
        metric_value(before, "rag_chat_requests_total", 'mode="general"') >= 1
    assert metric_value(after, "rag_http_requests_total", 'method="POST",path="/chat",status="200"') - \
        metric_value(before, "rag_http_requests_total", 'method="POST",path="/chat",status="200"') >= 1
    # dynamic ids are collapsed to :id in path labels
    assert metric_value(after, "rag_http_requests_total", 'path="/sessions/:id"') >= 1
    assert metric_value(after, "rag_chat_latency_seconds_count") - \
        metric_value(before, "rag_chat_latency_seconds_count") >= 1


def test_route_label_normalises_dynamic_ids():
    assert metrics.route_label("/chat") == "/chat"
    assert metrics.route_label("/sessions/8a707f24ed7b483bac201cedb995c779") == "/sessions/:id"
    assert metrics.route_label("/upload/documents/8a707f24-ed7b-483b-ac20-1cedb995c779/text") == \
        "/upload/documents/:id/text"
    assert metrics.route_label("/admin/sessions/abc123") == "/admin/sessions/abc123"   # short slugs untouched


def test_token_and_cost_metrics_from_chat(client, mock_llm):
    from backend import usage

    fake_llm_tokens(mock_llm, tokens_in=1000, tokens_out=500)
    before = scrape(client)
    client.post("/chat", json={"query": "Hello there friend"})
    after = scrape(client)

    labels = 'model="gemini-flash-lite-latest"'
    token_in = (labels, 'direction="input"')
    token_out = (labels, 'direction="output"')
    assert metric_value(after, "rag_llm_tokens_total", token_in) - \
        metric_value(before, "rag_llm_tokens_total", token_in) == 1000
    assert metric_value(after, "rag_llm_tokens_total", token_out) - \
        metric_value(before, "rag_llm_tokens_total", token_out) == 500
    expected = usage.estimate_cost("gemini-flash-lite-latest", 1000, 500)
    got_cost = metric_value(after, "rag_llm_cost_usd_total", labels) - \
        metric_value(before, "rag_llm_cost_usd_total", labels)
    assert abs(got_cost - expected) < 1e-6


# ---------- cache + web search ----------
def test_cache_events_are_counted(client, mock_llm):
    before = scrape(client)
    client.post("/chat", json={"query": "Hello there friend"})                  # miss + saved
    replay = client.post("/chat", json={"query": "Hello there friend"}).json()  # replay
    assert replay["cached"] is True
    after = scrape(client)
    assert metric_value(after, "rag_cache_events_total", 'result="miss"') - \
        metric_value(before, "rag_cache_events_total", 'result="miss"') >= 1
    assert metric_value(after, "rag_cache_events_total", 'result="saved"') - \
        metric_value(before, "rag_cache_events_total", 'result="saved"') >= 1
    assert metric_value(after, "rag_cache_events_total", 'result="replay"') - \
        metric_value(before, "rag_cache_events_total", 'result="replay"') >= 1


def test_web_search_outcomes_are_counted(client, mock_llm, monkeypatch):
    from backend import web_search

    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    results = [{"title": "Berlin weather", "url": "https://weather.example/berlin",
                "snippet": "Berlin is 12 degrees today."}]
    monkeypatch.setattr(web_search, "search", lambda q, k=web_search.MAX_RESULTS: results)
    before = scrape(client)
    client.post("/chat", json={"query": "How is the weather in Berlin today?", "use_cache": False})
    after = scrape(client)
    assert metric_value(after, "rag_web_search_requests_total", 'outcome="results"') - \
        metric_value(before, "rag_web_search_requests_total", 'outcome="results"') >= 1

    monkeypatch.setattr(web_search, "search", lambda q, k=web_search.MAX_RESULTS: [])
    client.post("/chat", json={"query": "What is the latest news about comets?", "use_cache": False})
    after2 = scrape(client)
    assert metric_value(after2, "rag_web_search_requests_total", 'outcome="empty"') - \
        metric_value(after, "rag_web_search_requests_total", 'outcome="empty"') >= 1


# ---------- ingestion + connector outcomes ----------
def test_ingest_and_connector_outcome_metrics(client, mock_llm):
    before = scrape(client)
    upload_file(client, "ok.txt", b"Observability metrics test document.")
    after_ok = scrape(client)
    assert metric_value(after_ok, "rag_ingest_jobs_total", 'status="ready"') - \
        metric_value(before, "rag_ingest_jobs_total", 'status="ready"') >= 1

    r = client.post("/upload/", files={"file": ("blank.txt", io.BytesIO(b"   \n "), "text/plain")})
    job = wait_for_job(client, r.json()["job_id"])
    assert job["status"] == "failed"
    after_fail = scrape(client)
    assert metric_value(after_fail, "rag_ingest_jobs_total", 'status="failed"') - \
        metric_value(before, "rag_ingest_jobs_total", 'status="failed"') >= 1

    site = {"https://site.test/": "<html><body><p>Metrics connector page text.</p></body></html>"}
    client.app.state.connectors.fetcher = lambda url: {"url": url, "html": site[url], "content_type": "text/html"}
    c = client.post("/admin/connectors", json={"url": "https://site.test/"}).json()
    client.post(f"/admin/connectors/{c['id']}/sync")
    import time
    for _ in range(200):
        if client.get("/admin/connectors").json()[0]["status"] == "idle":
            break
        time.sleep(0.05)
    after_conn = scrape(client)
    assert metric_value(after_conn, "rag_connector_syncs_total", 'status="ok"') - \
        metric_value(before, "rag_connector_syncs_total", 'status="ok"') >= 1


# ---------- health ----------
def test_health_includes_version_and_ingest_queue(client):
    health = client.get("/health").json()
    assert health["status"] == "healthy" and health["version"]
    assert health["ingest_queue"] == {"queued": 0, "processing": 0}

    ingest = client.app.state.ingest
    ingest.stop()                                 # leave an upload queued
    try:
        r = client.post("/upload/", files={"file": ("queued.txt", io.BytesIO(b"Queued text here."), "text/plain")})
        assert r.status_code == 200
        queued = client.get("/health").json()["ingest_queue"]
        assert queued["queued"] >= 1
        client.post(f"/upload/jobs/{r.json()['job_id']}/cancel")
    finally:
        ingest.start()


# ---------- optional Sentry hook ----------
def test_sentry_hook_is_optional_and_forwards_exceptions(monkeypatch):
    app_module = sys.modules["backend.app"]
    monkeypatch.setattr(app_module, "_sentry_enabled", False)
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert app_module.init_sentry() is False
    app_module.capture_exception(RuntimeError("ignored"))        # no-op, never raises

    calls = []
    fake = types.ModuleType("sentry_sdk")
    fake.init = lambda **kw: calls.append(("init", kw))
    fake.capture_exception = lambda exc: calls.append(("capture", type(exc).__name__))
    monkeypatch.setitem(sys.modules, "sentry_sdk", fake)
    monkeypatch.setenv("SENTRY_DSN", "https://key@example.invalid/1")
    assert app_module.init_sentry() is True
    init_kwargs = calls[0][1]
    assert calls[0][0] == "init" and init_kwargs["dsn"] == "https://key@example.invalid/1"
    assert init_kwargs["traces_sample_rate"] == 0.0
    app_module.capture_exception(ValueError("boom"))
    assert ("capture", "ValueError") in calls
