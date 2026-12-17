# backend/connectors.py - URL crawl connectors with scheduled sync (Phase 1 · PR 2)
"""A connector watches a small site (start URL + same-domain links, up to
max_pages). Syncing crawls the pages, extracts text, and feeds new/changed
pages through the normal background ingestion pipeline (ingest jobs), so they
get the same chunking, embeddings, workspace isolation and ACLs as uploads.

- Unchanged pages (same content hash) are skipped.
- Changed pages replace their previous document; vanished pages remove it
  (only when the crawl itself had no fetch errors).
- Connectors can run manually (`POST /admin/connectors/{id}/sync`) or on a
  schedule (`schedule_minutes`); a background thread polls due connectors.
- Only public http/https addresses are fetched (private/loopback/link-local
  ranges are refused; `CONNECTOR_ALLOW_PRIVATE_URLS=true` overrides for tests).
"""
import hashlib
import ipaddress
import os
import re
import socket
import threading
import time
import uuid
from collections import deque
from datetime import datetime, UTC
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from lxml import html as lxml_html

from backend import metrics

CONNECTOR_UA = "ProductionRAG-Connector/1.0 (+self-hosted)"
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
FETCH_TIMEOUT = 10.0


class ConnectorError(RuntimeError):
    pass


# ---------- URL safety & fetching ----------
def is_safe_url(url: str) -> bool:
    """Only public http(s) URLs. Blocks localhost, private, loopback, link-local
    and reserved IP ranges (SSRF guard) unless overridden for local testing."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if os.getenv("CONNECTOR_ALLOW_PRIVATE_URLS", "false").strip().lower() in ("1", "true", "yes", "on"):
            return True
        host = parsed.hostname.lower()
        if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                    or ip.is_multicast or ip.is_unspecified):
                return False
        return True
    except Exception:
        return False


def fetch_page(url: str, timeout: float = FETCH_TIMEOUT) -> dict:
    """Fetch one HTML page, checking every redirect hop for unsafe targets."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        if not is_safe_url(current):
            raise ConnectorError("URL is not allowed (only public http/https addresses)")
        try:
            response = requests.get(current, timeout=timeout, stream=True, allow_redirects=False,
                                    headers={"User-Agent": CONNECTOR_UA})
        except requests.RequestException as exc:
            raise ConnectorError(f"fetch failed: {type(exc).__name__}") from exc
        try:
            if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
                current = urljoin(current, response.headers["location"])
                continue
            if response.status_code >= 400:
                raise ConnectorError(f"HTTP {response.status_code}")
            content_type = (response.headers.get("content-type") or "").lower()
            if content_type and "html" not in content_type:
                raise ConnectorError(f"unsupported content-type {content_type[:40]}")
            chunks, size = [], 0
            for chunk in response.iter_content(65536):
                size += len(chunk)
                if size > MAX_PAGE_BYTES:
                    raise ConnectorError("page too large")
                chunks.append(chunk)
            raw = b"".join(chunks)
            encoding = response.encoding
            if not encoding or encoding.lower() == "iso-8859-1":
                encoding = "utf-8"
            try:
                html = raw.decode(encoding, errors="replace")
            except LookupError:
                html = raw.decode("utf-8", errors="replace")
            return {"url": current, "html": html, "content_type": content_type}
        finally:
            response.close()
    raise ConnectorError("too many redirects")


# ---------- HTML parsing & crawling ----------
def parse_html(html: str, base_url: str) -> dict:
    """Title, readable text (scripts/styles stripped) and absolute page links."""
    try:
        root = lxml_html.fromstring(html or "<html></html>")
    except Exception:
        return {"title": "", "text": " ".join((html or "").split()), "links": []}
    for node in root.xpath("//script|//style|//noscript"):
        node.drop_tree()
    title = ""
    title_nodes = root.xpath("//title/text()")
    if title_nodes and title_nodes[0].strip():
        title = title_nodes[0].strip()
    if not title:
        h1_nodes = root.xpath("//h1//text()")
        if h1_nodes:
            title = " ".join("".join(h1_nodes).split())
    text = "\n".join(line.strip() for line in root.text_content().splitlines() if line.strip())
    links = []
    seen = set()
    base_host = urlparse(base_url).netloc.lower()
    for href in root.xpath("//a/@href"):
        href = (href or "").strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
            continue
        absolute = urljoin(base_url, href).split("#")[0]
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        if parsed.netloc.lower() != base_host:
            continue                       # keep the crawl on the connector's site
        if absolute in seen:
            continue
        seen.add(absolute)
        links.append(absolute)
    return {"title": title, "text": text, "links": links}


def crawl(start_url: str, max_pages: int = 10, same_domain: bool = True, fetcher=None) -> tuple[list, list]:
    """Breadth-first crawl from start_url. Returns (pages, errors)."""
    fetcher = fetcher or fetch_page
    start_host = urlparse(start_url).netloc.lower()
    queue = deque([start_url])
    seen = {start_url}
    pages, errors = [], []
    while queue and len(pages) < max(1, int(max_pages)):
        url = queue.popleft()
        try:
            page = fetcher(url)
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)[:200]})
            continue
        final_url = page.get("url") or url
        html = page.get("html") or ""
        parsed = parse_html(html, final_url)
        pages.append({"url": url, "final_url": final_url, "title": parsed["title"],
                      "text": parsed["text"], "html": html, "links": parsed["links"]})
        for link in parsed["links"]:
            # Stay on the connector's site (parse_html already drops other hosts).
            if urlparse(link).netloc.lower() != start_host:
                continue
            if link in seen or len(seen) >= max(1, int(max_pages)) * 4:
                continue
            seen.add(link)
            queue.append(link)
    return pages, errors


# ---------- sync ----------
def _page_filename(page: dict, url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    base = path.rsplit("/", 1)[-1] if path else ""
    if not base:
        base = page.get("title") or urlparse(url).netloc or "page"
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-")[:80] or "page"
    if not base.lower().endswith((".html", ".htm")):
        base += ".html"
    return base


def _wait_for_job(store, job_id: str, timeout: float = 120.0) -> dict | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = store.get_ingest_job(job_id)
        if job and job["status"] in store.INGEST_DONE:
            return job
        time.sleep(0.05)
    return store.get_ingest_job(job_id)


def _workspace_documents(upload_mod, workspace_id: str) -> dict:
    return {k: v for k, v in upload_mod.documents_metadata.items()
            if (v.get("workspace_id") or "default") == workspace_id}


def sync_connector(app, connector_id: str, fetcher=None) -> dict | None:
    """Crawl one connector and reconcile its pages with the document index."""
    from backend.routes import upload as up

    store = app.state.store
    connector = store.get_connector(connector_id)
    if not connector:
        return None
    store.update_connector(connector_id, status="running", last_error=None)
    summary = {"pages": 0, "added": 0, "updated": 0, "removed": 0, "unchanged": 0, "errors": []}
    try:
        pages, errors = crawl(connector["url"], connector["max_pages"],
                              bool(connector["same_domain"]), fetcher)
        summary["pages"] = len(pages)
        summary["errors"] = errors
        workspace = connector["workspace_id"]
        visibility = connector.get("visibility") or "workspace"
        seen_urls = set()

        for page in pages:
            url = page["url"]
            seen_urls.add(url)
            text = (page.get("text") or "").strip()
            if not text:
                summary["errors"].append({"url": url, "error": "no text extracted"})
                continue
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            existing_page = store.get_connector_page(connector_id, url)
            tracked_docs = {p["url"]: p for p in store.list_connector_pages(connector_id)}

            # 1. Same URL, same content, document still exists -> unchanged.
            if (existing_page and existing_page.get("content_hash") == content_hash
                    and existing_page.get("document_id") in up.documents_metadata):
                store.touch_connector_page(connector_id, url, time.time())
                summary["unchanged"] += 1
                continue

            # 2. Same content tracked under another URL of this connector -> reuse.
            sibling = next((p for p in tracked_docs.values()
                            if p["url"] != url and p.get("content_hash") == content_hash
                            and p.get("document_id") in up.documents_metadata), None)
            if sibling:
                if existing_page and existing_page.get("document_id") and existing_page["document_id"] != sibling["document_id"]:
                    up.remove_document(app, existing_page["document_id"])
                store.upsert_connector_page(connector_id, url, sibling["document_id"], content_hash,
                                            page.get("title") or sibling.get("title") or "", time.time())
                summary["unchanged"] += 1
                continue

            # 3. Same bytes already indexed in this workspace (e.g. manual upload) -> reuse.
            same_doc = next((d for d in _workspace_documents(up, workspace).values()
                             if d.get("content_hash") == content_hash), None)
            if same_doc:
                if existing_page and existing_page.get("document_id") and existing_page["document_id"] != same_doc["document_id"]:
                    up.remove_document(app, existing_page["document_id"])
                store.upsert_connector_page(connector_id, url, same_doc["document_id"], content_hash,
                                            page.get("title") or "", time.time())
                summary["unchanged"] += 1
                continue

            # 4. New or changed page -> replace old document (if any) with a fresh ingest job.
            old_doc_id = existing_page.get("document_id") if existing_page else None
            had_old = bool(old_doc_id and old_doc_id in up.documents_metadata)
            if had_old:
                up.remove_document(app, old_doc_id)
            doc_id = str(uuid.uuid4())
            folder = Path(up.DOCUMENTS_DIR) / doc_id
            folder.mkdir(parents=True, exist_ok=True)
            original_path = folder / "original.html"
            raw_html = (page.get("html") or f"<html><body>{text}</body></html>").encode("utf-8", errors="replace")
            original_path.write_bytes(raw_html)
            filename = _page_filename(page, url)
            job = app.state.ingest.submit(
                store, document_id=doc_id, workspace_id=workspace, user_id=connector.get("user_id"),
                filename=filename, file_type="html", original_path=str(original_path),
                content_hash=hashlib.sha256(raw_html).hexdigest(), chunk_size=1000, chunk_overlap=200,
                options={"custom_metadata": {"source_url": url, "connector": connector["name"]},
                         "visibility": visibility, "file_size": len(raw_html),
                         "upload_time": datetime.now(UTC).isoformat(),
                         "source_url": url, "connector_id": connector_id,
                         "connector_name": connector["name"]})
            final_job = _wait_for_job(store, job["id"], timeout=180)
            if final_job and final_job["status"] == "ready":
                store.upsert_connector_page(connector_id, url, doc_id, content_hash,
                                            page.get("title") or "", time.time())
                summary["updated" if had_old else "added"] += 1
            else:
                summary["errors"].append({"url": url,
                                          "error": (final_job or {}).get("error") or "indexing failed"})

        # Stale pages: only remove when the crawl had no fetch errors (a temporary
        # failure must not delete documents).
        if not errors:
            for tracked in store.list_connector_pages(connector_id):
                if tracked["url"] in seen_urls:
                    continue
                shared = [p for p in store.list_connector_pages(connector_id)
                          if p["url"] != tracked["url"] and p.get("document_id") == tracked.get("document_id")]
                if tracked.get("document_id") and not shared:
                    up.remove_document(app, tracked["document_id"])
                store.delete_connector_page(connector_id, tracked["url"])
                summary["removed"] += 1

        ok_pages = summary["added"] + summary["updated"] + summary["unchanged"]
        failed = (not pages and bool(errors)) or (pages and ok_pages == 0 and bool(summary["errors"]))
        schedule = int(connector.get("schedule_minutes") or 0)
        store.update_connector(
            connector_id,
            status="error" if failed else "idle",
            last_error=(summary["errors"][0]["error"] if failed and summary["errors"] else None),
            last_sync_at=time.time(),
            next_sync_at=(time.time() + schedule * 60 if schedule > 0 else None),
            last_summary=summary)
    except Exception as exc:
        store.update_connector(connector_id, status="error",
                               last_error=f"{type(exc).__name__}: {str(exc)[:200]}",
                               last_sync_at=time.time(), last_summary=summary)
    final = store.get_connector(connector_id)
    metrics.CONNECTOR_SYNCS.labels("ok" if final and final.get("status") == "idle" else "error").inc()
    return final


class ConnectorManager:
    """Scheduler thread: wakes regularly, syncs due/queued connectors one by one."""

    def __init__(self, app, fetcher=None):
        self.app = app
        self.fetcher = fetcher
        self._stop = threading.Event()
        self._wake = threading.Condition()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="connectors", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None

    def notify(self) -> None:
        with self._wake:
            self._wake.notify_all()

    def run_due_once(self) -> int:
        """Sync every currently due/queued connector; returns how many ran."""
        ran = 0
        for connector in self.app.state.store.due_connectors():
            if self._stop.is_set():
                break
            if connector["status"] != "queued":
                self.app.state.store.update_connector(connector["id"], status="queued")
            sync_connector(self.app, connector["id"], self.fetcher)
            ran += 1
        return ran

    def _loop(self) -> None:
        try:
            poll = float(os.getenv("CONNECTOR_POLL_SECONDS", "15") or 15)
        except ValueError:
            poll = 15.0
        poll = max(0.1, poll)
        while not self._stop.is_set():
            try:
                self.run_due_once()
            except Exception as exc:
                print(f"⚠️ Connector scheduler error: {type(exc).__name__}: {exc}")
            with self._wake:
                self._wake.wait(timeout=poll)
