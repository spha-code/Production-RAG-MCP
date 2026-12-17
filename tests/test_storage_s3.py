# tests/test_storage_s3.py - S3/MinIO object storage adapter + app integration (Phase 1 · PR 8)
import io
import shutil
import time

import pytest

from helpers import sign_in, upload_file, wait_for_job, wait_upload


@pytest.fixture
def s3_env(tmp_path, monkeypatch):
    """An in-process fake S3 (moto) with storage env configured; no network."""
    from moto import mock_aws
    from backend import storage
    from backend.routes.upload import documents_metadata

    with mock_aws():
        monkeypatch.setenv("STORAGE_BACKEND", "s3")
        monkeypatch.setenv("S3_BUCKET", "rag-test-bucket")
        monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
        monkeypatch.setenv("S3_REGION", "us-east-1")
        monkeypatch.setenv("S3_PREFIX", "documents")
        monkeypatch.setenv("S3_AUTO_CREATE_BUCKET", "true")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
        monkeypatch.delenv("S3_ACCESS_KEY_ID", raising=False)
        monkeypatch.delenv("S3_SECRET_ACCESS_KEY", raising=False)
        monkeypatch.chdir(tmp_path)
        storage.reset_storage()
        yield storage
        storage.reset_storage()
        documents_metadata.clear()


def _keys(docstore, prefix="documents/"):
    page = docstore.client.list_objects_v2(Bucket=docstore.bucket, Prefix=prefix)
    return sorted(obj["Key"] for obj in page.get("Contents", []))


def test_s3_adapter_roundtrip_listing_cache_and_prefix_delete(s3_env):
    storage = s3_env
    docstore = storage.get_storage()
    assert docstore.backend == "s3"
    assert "rag-test-bucket" in docstore.describe() and "secret" not in docstore.describe().lower()

    # bucket auto-created, objects stored under the configured prefix
    local = docstore.write_bytes("abc/original.txt", b"hello object storage")
    assert local == docstore.local_path("documents/abc/original.txt") == docstore.root / "abc" / "original.txt"
    assert local.read_bytes() == b"hello object storage"
    docstore.write_text("abc/meta.json", '{"document_id": "abc"}')
    assert _keys(docstore) == ["documents/abc/meta.json", "documents/abc/original.txt"]

    # paths and keys are interchangeable; reads come from S3
    assert docstore.exists("documents/abc/original.txt") is True
    assert docstore.exists("abc/missing.txt") is False
    assert docstore.read_bytes("documents/abc/original.txt") == b"hello object storage"
    assert docstore.read_text("abc/meta.json") == '{"document_id": "abc"}'
    assert docstore.read_text("abc/nope.json") is None
    assert docstore.list_files("abc") == ["meta.json", "original.txt"]
    assert docstore.list_documents() == ["abc"]
    with pytest.raises(FileNotFoundError):
        docstore.read_bytes("abc/missing.txt")

    # S3 is the source of truth: a missing local cache is re-downloaded
    shutil.rmtree(docstore.root / "abc")
    assert not local.exists()
    restored = docstore.materialize("documents/abc/original.txt")
    assert restored == local and restored.read_bytes() == b"hello object storage"
    # a different doc_id shares no prefix with abc (delete is scoped)
    docstore.write_bytes("abcdef/original.txt", b"other")
    docstore.delete_prefix("abc")
    assert docstore.list_documents() == ["abcdef"]
    assert _keys(docstore) == ["documents/abcdef/original.txt"]
    assert not (docstore.root / "abc").exists()
    docstore.delete("abcdef/original.txt")
    assert docstore.list_documents() == []


def test_s3_bucket_required_and_missing_bucket_respects_auto_create(s3_env, monkeypatch):
    storage = s3_env
    storage.reset_storage()
    monkeypatch.setenv("S3_BUCKET", "")
    with pytest.raises(storage.StorageError, match="S3_BUCKET"):
        storage.get_storage()

    storage.reset_storage()
    monkeypatch.setenv("S3_BUCKET", "not-created")
    monkeypatch.setenv("S3_AUTO_CREATE_BUCKET", "false")
    with pytest.raises(storage.StorageError, match="does not exist"):
        storage.get_storage()


def test_upload_chat_library_and_restart_from_s3(s3_env, tmp_path):
    """Upload via the real app into fake S3, delete local caches and the local
    index, restart the app: documents and text are restored from S3."""
    from fastapi.testclient import TestClient
    from backend import storage
    from backend.app import app
    from backend.routes.upload import documents_metadata

    storage.reset_storage()
    with TestClient(app) as client:
        assert app.state.storage.backend == "s3"
        sign_in(client)
        response = upload_file(client, "s3-notes.txt", b"The Orion launch code is MANGO-77.")
        assert response.status_code == 200
        doc_id = response.json()["document_id"]
        docstore = storage.get_storage()
        keys = _keys(docstore)
        assert f"documents/{doc_id}/original.txt" in keys
        assert f"documents/{doc_id}/meta.json" in keys
        assert client.get(f"/upload/documents/{doc_id}/text").json()["text"].strip() == \
            "The Orion launch code is MANGO-77."

        # local cache loss is harmless: text is fetched from S3 again
        shutil.rmtree(tmp_path / "documents")
        assert client.get(f"/upload/documents/{doc_id}/text").json()["text"].strip() == \
            "The Orion launch code is MANGO-77."

    # Simulate a fresh instance: no local metadata, no local documents, no local index.
    documents_metadata.clear()
    shutil.rmtree(tmp_path / "documents", ignore_errors=True)
    shutil.rmtree(tmp_path / "chroma", ignore_errors=True)
    storage.reset_storage()
    with TestClient(app) as client2:
        sign_in(client2)
        docs = client2.get("/upload/documents").json()
        assert docs["total_documents"] == 1
        restored = docs["documents"][0]
        assert restored["document_id"] == doc_id and restored["filename"] == "s3-notes.txt"
        assert restored["original_path"].replace("\\", "/").endswith(f"{doc_id}/original.txt")
        hits = client2.post("/search", json={"query": "Orion launch code MANGO-77"}).json()
        assert hits and hits[0]["doc_id"] == doc_id


def test_s3_failed_job_keeps_original_for_retry_and_cancel_deletes_objects(s3_env):
    from fastapi.testclient import TestClient
    from backend import storage
    from backend.app import app

    storage.reset_storage()
    with TestClient(app) as client:
        sign_in(client)
        # blank file -> job fails but the original stays in S3 for a retry
        raw = client.post("/upload/", files={"file": ("blank.txt", io.BytesIO(b"   \n"), "text/plain")},
                          data={"chunk_size": 500, "chunk_overlap": 50})
        assert raw.status_code == 200
        job = wait_upload(client, raw)[1]
        doc_id = raw.json()["document_id"]
        assert job["status"] == "failed"
        docstore = storage.get_storage()
        assert docstore.exists(job["original_path"])
        assert f"documents/{doc_id}/original.txt" in _keys(docstore)

        # operator fixes the stored original; Retry re-reads it from S3
        docstore.write_bytes(job["original_path"], b"Recovered text about retry handling in S3.")
        retry = client.post(f"/upload/jobs/{job['id']}/retry")
        assert retry.status_code == 200
        done = wait_for_job(client, job["id"])
        assert done["status"] == "ready"
        hits = client.post("/search", json={"query": "retry handling S3 recovered"}).json()
        assert hits and hits[0]["doc_id"] == doc_id

        # delete removes the document from S3, the local cache and the library
        assert client.delete(f"/upload/documents/{doc_id}").status_code == 200
        assert _keys(docstore) == []
        assert not (docstore.root / doc_id).exists()
        assert client.get("/upload/documents").json()["total_documents"] == 0

        # a queued job cancelled before it starts also removes its S3 objects
        # (block the worker so the job stays queued)
        client.app.state.ingest.stop()
        queued = client.post("/upload/", files={"file": ("later.txt", io.BytesIO(b"Later document text."),
                                                          "text/plain")},
                             data={"chunk_size": 500, "chunk_overlap": 50})
        assert queued.status_code == 200
        queued_doc = queued.json()["document_id"]
        assert f"documents/{queued_doc}/original.txt" in _keys(docstore)
        cancelled = client.post(f"/upload/jobs/{queued.json()['job_id']}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
        assert f"documents/{queued_doc}/original.txt" not in _keys(docstore)
        assert not (docstore.root / queued_doc).exists()


def test_connector_sync_stores_pages_in_s3_and_delete_cleans_bucket(s3_env):
    from fastapi.testclient import TestClient
    from backend import storage
    from backend.app import app
    from backend.connectors import ConnectorError

    site = {
        "https://site.test/start": "<html><head><title>Start</title></head><body><h1>Welcome</h1>"
                                   "<p>The alpha protocol is described in this handbook.</p>"
                                   "<a href='/page2'>Next</a></body></html>",
        "https://site.test/page2": "<html><head><title>Second</title></head><body>"
                                   "<p>Page two mentions the delta calibration procedure.</p></body></html>",
    }

    def fetcher(url):
        if url not in site:
            raise ConnectorError("HTTP 404")
        return {"url": url, "html": site[url], "content_type": "text/html"}

    def wait_connector(client, connector_id, timeout=30.0):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            last = next((c for c in client.get("/admin/connectors").json() if c["id"] == connector_id), None)
            if last and last["status"] not in ("queued", "running"):
                return last
            time.sleep(0.05)
        raise AssertionError(f"connector did not finish: {last}")

    storage.reset_storage()
    with TestClient(app) as client:
        sign_in(client)
        client.app.state.connectors.fetcher = fetcher
        c = client.post("/admin/connectors", json={"name": "Site docs", "url": "https://site.test/start"}).json()
        assert client.post(f"/admin/connectors/{c['id']}/sync").status_code == 200
        done = wait_connector(client, c["id"])
        assert done["status"] == "idle" and done["last_summary"]["added"] == 2
        docstore = storage.get_storage()
        keys = _keys(docstore)
        originals = [k for k in keys if k.endswith("/original.html")]
        metas = [k for k in keys if k.endswith("/meta.json")]
        assert len(originals) == 2 and len(metas) == 2
        docs = client.get("/upload/documents").json()
        assert docs["total_documents"] == 2
        assert all(d.get("source_url", "").startswith("https://site.test/") for d in docs["documents"])
        hits = client.post("/search", json={"query": "delta calibration procedure"}).json()
        assert hits and hits[0]["file"] == "page2.html"

        # deleting the connector removes its synced documents and their S3 objects
        assert client.delete(f"/admin/connectors/{c['id']}").status_code == 200
        assert _keys(docstore) == []
        assert client.get("/upload/documents").json()["total_documents"] == 0
