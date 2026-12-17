# tests/test_connectors.py - URL crawl connectors, scheduled sync, safety, admin API (Phase 1 · PR 2)
import time

import pytest

from helpers import sign_in
from backend import connectors
from backend.connectors import ConnectorError


# ---------- unit: URL safety, parsing, crawling ----------
def test_url_safety_blocks_private_and_non_http_addresses():
    for bad in ("http://127.0.0.1/", "http://localhost/", "http://10.0.0.5/",
                "http://192.168.1.10/", "http://169.254.169.254/latest/meta-data/",
                "file:///etc/passwd", "ftp://example.org/x", "javascript:alert(1)",
                "http://[::1]/", "http://foo.local/"):
        assert not connectors.is_safe_url(bad), bad
    assert connectors.is_safe_url("https://93.184.216.34/page")     # public literal IP, no DNS needed
    with pytest.raises(ConnectorError):
        connectors.fetch_page("http://127.0.0.1/")


def test_parse_html_extracts_title_text_and_same_host_links():
    html = """<html><head><title>Guide Title</title><style>.x{display:none}</style></head>
      <body><script>alert('secret')</script><h1>Heading</h1><p>Reduce sodium.</p>
      <a href="/page2#frag">Page 2</a><a href="/page2">dup</a>
      <a href="https://other.example/x">external</a><a href="mailto:a@b.c">mail</a>
      <a href="relative/page3">relative</a></body></html>"""
    parsed = connectors.parse_html(html, "https://docs.example.org/start")
    assert parsed["title"] == "Guide Title"
    assert "Reduce sodium." in parsed["text"]
    assert "alert" not in parsed["text"] and "display:none" not in parsed["text"]
    assert parsed["links"] == ["https://docs.example.org/page2",
                               "https://docs.example.org/relative/page3"]


def test_crawl_stays_on_site_respects_max_pages_and_reports_errors():
    site = {
        "https://site.test/start": "<html><body>Start page<a href='/b'>B</a><a href='/c'>C</a>"
                                   "<a href='https://elsewhere.test/x'>X</a></body></html>",
        "https://site.test/b": "<html><body>Page B<a href='/c'>C</a><a href='/missing'>M</a></body></html>",
        "https://site.test/c": "<html><body>Page C</body></html>",
    }

    def fetcher(url):
        if url not in site:
            raise ConnectorError("HTTP 404")
        return {"url": url, "html": site[url], "content_type": "text/html"}

    pages, errors = connectors.crawl("https://site.test/start", max_pages=2, fetcher=fetcher)
    assert len(pages) == 2 and errors == []
    assert [p["url"] for p in pages] == ["https://site.test/start", "https://site.test/b"]

    pages, errors = connectors.crawl("https://site.test/start", max_pages=10, fetcher=fetcher)
    assert len(pages) == 3                       # never leaves the site, never loops
    assert all("elsewhere.test" not in p["url"] for p in pages)
    assert errors and errors[0]["url"] == "https://site.test/missing" and "404" in errors[0]["error"]


# ---------- helpers for API/sync tests ----------
SITE = {
    "https://site.test/start": "<html><head><title>Start</title></head><body><h1>Welcome</h1>"
                               "<p>The alpha protocol is described in this handbook.</p>"
                               "<a href='/page2'>Next</a><a href='https://other.test/x'>External</a></body></html>",
    "https://site.test/page2": "<html><head><title>Second</title></head><body>"
                               "<p>Page two mentions the delta calibration procedure.</p></body></html>",
}


def fake_fetcher(site=None):
    pages = site if site is not None else SITE

    def fetch(url):
        if url not in pages:
            raise ConnectorError("HTTP 404")
        return {"url": url, "html": pages[url], "content_type": "text/html"}

    return fetch


def wait_connector(client, connector_id, timeout=30.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        items = client.get("/admin/connectors").json()
        last = next((c for c in items if c["id"] == connector_id), None)
        if last and last["status"] not in ("queued", "running"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"connector {connector_id} did not finish: {last}")


def make_connector(client, url="https://site.test/start", **extra):
    r = client.post("/admin/connectors", json={"name": "Site docs", "url": url, **extra})
    assert r.status_code == 200, r.text
    return r.json()


# ---------- admin API ----------
def test_connector_crud_validation_and_audit(client):
    assert client.post("/admin/connectors", json={"url": "not-a-url"}).status_code == 400
    assert client.post("/admin/connectors", json={"url": "ftp://site.test/"}).status_code == 400
    assert client.post("/admin/connectors", json={"url": "https://site.test/", "max_pages": 0}).status_code == 400
    assert client.post("/admin/connectors", json={"url": "https://site.test/", "schedule_minutes": -1}).status_code == 400
    assert client.post("/admin/connectors", json={"url": "https://site.test/", "visibility": "public"}).status_code == 400
    assert client.post("/admin/connectors", json={"url": "https://site.test/", "workspace_id": "nope"}).status_code == 400

    c = client.post("/admin/connectors", json={"url": "https://site.test/start"}).json()
    assert c["name"] == "site.test" and c["status"] == "idle" and c["enabled"] == 1
    assert c["workspace_id"] == "default" and c["page_count"] == 0

    listed = client.get("/admin/connectors").json()
    assert any(x["id"] == c["id"] for x in listed)

    updated = client.put(f"/admin/connectors/{c['id']}",
                         json={"name": "Docs site", "schedule_minutes": 30, "max_pages": 5}).json()
    assert updated["name"] == "Docs site" and updated["schedule_minutes"] == 30 and updated["max_pages"] == 5

    actions = [e["action"] for e in client.get("/admin/audit").json()["entries"]]
    assert "connector.create" in actions and "connector.update" in actions

    assert client.delete(f"/admin/connectors/{c['id']}").status_code == 200
    assert client.get("/admin/connectors").json() == []
    assert client.put(f"/admin/connectors/{c['id']}", json={"name": "x"}).status_code == 404
    assert client.post(f"/admin/connectors/{c['id']}/sync").status_code == 404


# ---------- sync ----------
def test_sync_crawls_pages_indexes_documents_and_isolates_workspace(client):
    client.app.state.connectors.fetcher = fake_fetcher()
    c = make_connector(client)

    assert client.post(f"/admin/connectors/{c['id']}/sync").status_code == 200
    done = wait_connector(client, c["id"])
    assert done["status"] == "idle" and done["last_error"] is None
    assert done["last_summary"]["added"] == 2 and done["last_summary"]["errors"] == []
    assert done["page_count"] == 2 and done["next_sync_at"] is None      # manual connector

    pages = client.get(f"/admin/connectors/{c['id']}/pages").json()
    assert {p["url"] for p in pages} == {"https://site.test/start", "https://site.test/page2"}
    assert all(p["document_id"] for p in pages)

    docs = client.get("/upload/documents").json()
    assert docs["total_documents"] == 2
    names = {d["filename"] for d in docs["documents"]}
    assert names == {"start.html", "page2.html"}
    for d in docs["documents"]:
        assert d["workspace_id"] == "default" and d["visibility"] == "workspace"
        assert d["connector_id"] == c["id"] and d["connector_name"] == "Site docs"
        assert d["source_url"].startswith("https://site.test/")
        assert d["custom_metadata"]["connector"] == "Site docs"

    hits = client.post("/search", json={"query": "alpha protocol handbook"}).json()
    assert hits and hits[0]["file"] == "start.html"
    hits = client.post("/search", json={"query": "delta calibration procedure"}).json()
    assert hits and hits[0]["file"] == "page2.html"

    # synced documents belong to the connector's workspace: another user sees nothing
    client.post("/auth/logout")
    sign_in(client, email="other@example.com", password="other-pass-1", name="Other")
    assert client.get("/upload/documents").json()["total_documents"] == 0
    assert client.post("/search", json={"query": "alpha protocol handbook"}).json() == []


def test_resync_skips_unchanged_updates_changed_and_removes_deleted_pages(client):
    site = {k: v for k, v in SITE.items()}
    client.app.state.connectors.fetcher = fake_fetcher(site)
    c = make_connector(client)
    client.post(f"/admin/connectors/{c['id']}/sync")
    wait_connector(client, c["id"])
    first_pages = {p["url"]: p["document_id"] for p in client.get(f"/admin/connectors/{c['id']}/pages").json()}

    # Nothing changed -> unchanged, documents are not re-indexed.
    client.post(f"/admin/connectors/{c['id']}/sync")
    done = wait_connector(client, c["id"])
    assert done["last_summary"]["unchanged"] == 2
    assert done["last_summary"]["added"] == done["last_summary"]["updated"] == 0
    again_pages = {p["url"]: p["document_id"] for p in client.get(f"/admin/connectors/{c['id']}/pages").json()}
    assert again_pages == first_pages

    # Start page content changes, page2 disappears from the site.
    site["https://site.test/start"] = (
        "<html><head><title>Start</title></head><body><h1>Welcome</h1>"
        "<p>The gamma protocol replaces the previous guidance entirely.</p></body></html>")
    site.pop("https://site.test/page2")
    client.post(f"/admin/connectors/{c['id']}/sync")
    done = wait_connector(client, c["id"])
    summary = done["last_summary"]
    assert summary["updated"] == 1 and summary["removed"] == 1

    docs = client.get("/upload/documents").json()
    assert docs["total_documents"] == 1 and docs["documents"][0]["filename"] == "start.html"
    assert "gamma protocol" in docs["documents"][0]["preview"]
    # old chunks are gone from retrieval; new content is searchable
    assert client.post("/search", json={"query": "alpha protocol handbook"}).json() == []
    assert client.post("/search", json={"query": "delta calibration procedure"}).json() == []
    hits = client.post("/search", json={"query": "gamma protocol guidance"}).json()
    assert hits and hits[0]["file"] == "start.html"


def test_connector_sync_error_and_delete_removes_synced_documents(client):
    client.app.state.connectors.fetcher = fake_fetcher({"https://site.test/start": SITE["https://site.test/start"]})
    c = make_connector(client)
    client.post(f"/admin/connectors/{c['id']}/sync")
    done = wait_connector(client, c["id"])
    assert done["status"] == "idle"
    assert client.get("/upload/documents").json()["total_documents"] >= 1

    # deleting the connector removes the documents it owns
    assert client.delete(f"/admin/connectors/{c['id']}").status_code == 200
    assert client.get("/upload/documents").json()["total_documents"] == 0
    assert client.post("/search", json={"query": "alpha protocol handbook"}).json() == []

    # a site that cannot be fetched marks the connector as error with a message
    def broken(url):
        raise ConnectorError("HTTP 503")

    client.app.state.connectors.fetcher = broken
    bad = make_connector(client, url="https://site.test/down")
    client.post(f"/admin/connectors/{bad['id']}/sync")
    done = wait_connector(client, bad["id"])
    assert done["status"] == "error" and "503" in done["last_error"]
    assert done["last_summary"]["pages"] == 0


def test_scheduler_runs_due_connectors_and_respects_schedule(client):
    client.app.state.connectors.fetcher = fake_fetcher()
    c = make_connector(client, schedule_minutes=1)
    assert c["next_sync_at"] is None                    # due immediately

    manager = client.app.state.connectors
    assert manager.run_due_once() == 1
    refreshed = client.get("/admin/connectors").json()[0]
    assert refreshed["status"] == "idle" and refreshed["last_summary"]["added"] == 2
    assert refreshed["next_sync_at"] is not None and refreshed["next_sync_at"] > time.time()
    assert manager.run_due_once() == 0                  # not due for another minute

    # make it due again -> synced again (unchanged pages)
    client.app.state.store.update_connector(c["id"], next_sync_at=time.time() - 1)
    assert manager.run_due_once() == 1
    refreshed = client.get("/admin/connectors").json()[0]
    assert refreshed["last_summary"]["unchanged"] == 2

    # paused connectors are skipped by the scheduler
    client.app.state.store.update_connector(c["id"], enabled=0, next_sync_at=time.time() - 1)
    assert manager.run_due_once() == 0
