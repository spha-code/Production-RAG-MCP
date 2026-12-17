# tests/test_ingestion.py - background ingestion jobs, formats, OCR hook, retry/cancel (Phase 1 · PR 1)
import io
import time

from helpers import sign_in, upload_file, wait_for_job
from backend.routes import upload as upload_mod


def raw_upload(client, name, content: bytes, **data):
    return client.post("/upload/", files={"file": (name, io.BytesIO(content), "text/plain")},
                       data={"chunk_size": 500, "chunk_overlap": 50, **data})


def test_upload_returns_queued_job_and_job_reaches_ready(client):
    r = raw_upload(client, "note.txt", b"The launch code is BLUE-42.")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "queued" and data["job_id"]
    job = wait_for_job(client, data["job_id"])
    assert job["status"] == "ready" and job["progress"] == 100
    assert job["document_id"] == data["document_id"]
    assert job["attempts"] == 1
    assert job["result"]["total_chunks"] == 1

    # visible in workspace job list + admin overview; chunks are searchable
    assert any(j["id"] == data["job_id"] for j in client.get("/upload/jobs", params={"workspace_id": "default"}).json())
    assert any(j["id"] == data["job_id"] for j in client.get("/admin/jobs").json())
    hits = client.post("/search", json={"query": "launch code BLUE-42"}).json()
    assert hits and hits[0]["file"] == "note.txt"
    doc = client.get(f"/upload/documents/{data['document_id']}").json()
    assert doc["workspace_id"] == "default" and doc["content_hash"] and doc["total_chunks"] == 1
    assert doc["filename"] == "note.txt" and doc["visibility"] == "workspace"


def test_second_user_cannot_read_or_control_another_users_job(client, mock_llm):
    r = raw_upload(client, "own.txt", b"Private workspace text about zebras.")
    job_id = r.json()["job_id"]
    wait_for_job(client, job_id)
    client.post("/auth/logout")
    sign_in(client, email="other@example.com", password="other-pass-1", name="Other")
    assert client.get(f"/upload/jobs/{job_id}").status_code == 404
    assert client.post(f"/upload/jobs/{job_id}/retry").status_code == 404
    assert client.post(f"/upload/jobs/{job_id}/cancel").status_code == 404
    assert client.get("/upload/jobs").json() == []


def test_failed_job_keeps_file_and_can_be_retried(client):
    r = raw_upload(client, "broken.txt", b"   \n  ")          # no extractable text -> job fails
    assert r.status_code == 200
    data = r.json()
    job = wait_for_job(client, data["job_id"])
    assert job["status"] == "failed" and "No text" in job["error"]
    assert client.get("/upload/documents").json()["total_documents"] == 0

    # the original file is kept so the operator can fix/retry the same job
    path = upload_mod.Path(upload_mod.DOCUMENTS_DIR) / data["document_id"] / "original.txt"
    assert path.exists()
    path.write_bytes(b"Recovered document text about retry handling.")
    retry = client.post(f"/upload/jobs/{data['job_id']}/retry")
    assert retry.status_code == 200 and retry.json()["status"] == "queued"
    job = wait_for_job(client, data["job_id"])
    assert job["status"] == "ready" and job["attempts"] == 2
    hits = client.post("/search", json={"query": "retry handling recovered document"}).json()
    assert hits and hits[0]["file"] == "broken.txt"
    assert client.post(f"/upload/jobs/{data['job_id']}/retry").status_code == 400


def test_cancel_queued_job_removes_it_and_finished_jobs_cannot_be_cancelled(client):
    ingest = client.app.state.ingest
    ingest.stop()                          # pause the worker so the new job stays queued
    try:
        r = raw_upload(client, "cancel-me.txt", b"Cancel me please.")
        assert r.status_code == 200
        job_id, doc_id = r.json()["job_id"], r.json()["document_id"]
        assert client.get(f"/upload/jobs/{job_id}").json()["status"] == "queued"
        cancelled = client.post(f"/upload/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
        assert not (upload_mod.Path(upload_mod.DOCUMENTS_DIR) / doc_id).exists()
        assert client.post(f"/upload/jobs/{job_id}/cancel").status_code == 400
    finally:
        ingest.start()

    done = raw_upload(client, "done.txt", b"Finished documents stay.")
    job = wait_for_job(client, done.json()["job_id"])
    assert job["status"] == "ready"
    assert client.post(f"/upload/jobs/{job['id']}/cancel").status_code == 400


def test_new_formats_are_extracted_and_indexed(client):
    # XLSX
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Doses"
    ws.append(["Drug", "Dose"])
    ws.append(["Aspirin", "100 mg"])
    buf = io.BytesIO()
    wb.save(buf)
    r = upload_file(client, "doses.xlsx", buf.getvalue())
    assert r.status_code == 200
    job = wait_for_job(client, r.json()["job_id"])
    assert job["status"] == "ready", job
    text = client.get(f"/upload/documents/{r.json()['document_id']}/text").json()["text"]
    assert "Aspirin" in text and "100 mg" in text and "Sheet" in text

    # PPTX
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])          # Title Only
    slide.shapes.title.text = "Cardiology Update"
    box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
    box.text_frame.text = "Echo protocol changed"
    buf = io.BytesIO()
    prs.save(buf)
    r = upload_file(client, "deck.pptx", buf.getvalue())
    assert r.status_code == 200
    job = wait_for_job(client, r.json()["job_id"])
    assert job["status"] == "ready", job
    text = client.get(f"/upload/documents/{r.json()['document_id']}/text").json()["text"]
    assert "Cardiology Update" in text and "Echo protocol changed" in text

    # HTML (scripts/styles stripped)
    r = upload_file(client, "page.html",
                    b"<html><head><script>alert(1)</script><style>.x{}</style></head>"
                    b"<body><h1>Hypertension Guide</h1><p>Reduce sodium to 1500 mg.</p></body></html>")
    assert r.status_code == 200
    job = wait_for_job(client, r.json()["job_id"])
    assert job["status"] == "ready", job
    text = client.get(f"/upload/documents/{r.json()['document_id']}/text").json()["text"]
    assert "Hypertension Guide" in text and "1500 mg" in text
    assert "alert(1)" not in text and ".x{}" not in text

    assert client.get("/upload/documents").json()["total_documents"] == 3
    hits = client.post("/search", json={"query": "Hypertension Guide sodium 1500 mg"}).json()
    assert any(h["file"] == "page.html" for h in hits)


def test_scanned_pdf_pages_use_the_ocr_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(upload_mod, "_pdf_page_texts",
                        lambda path: ["", "A normal text page with plenty of text on it."])
    monkeypatch.setattr(upload_mod, "ocr_pdf_page",
                        lambda path, index: calls.append(index) or "OCR extracted sentence.")
    pages = upload_mod.extract_pages_from_pdf("fake.pdf")
    assert calls == [0]                                   # only the empty page is OCR'd
    assert "OCR extracted sentence." in pages[0]
    assert pages[1] == "A normal text page with plenty of text on it."

    # when OCR is unavailable the page simply stays empty instead of failing
    monkeypatch.setattr(upload_mod, "ocr_pdf_page", lambda path, index: "")
    pages = upload_mod.extract_pages_from_pdf("fake.pdf")
    assert pages[0] == ""
    assert upload_mod.ocr_pdf_page("no-such-file.pdf", 0) == ""   # never raises


def test_chroma_retry_recovers_from_transient_hnsw_error():
    import pytest
    from backend.app import chroma_retry

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Error executing plan: Internal error: Error creating hnsw segment reader: "
                               "Nothing found on disk")
        return "ok"

    assert chroma_retry(flaky) == "ok" and calls["n"] == 3

    def broken():
        raise RuntimeError("some other chroma error")

    with pytest.raises(RuntimeError, match="some other chroma error"):
        chroma_retry(broken)


def test_interrupted_jobs_are_requeued_on_startup(tmp_path):
    from backend.store import Store

    store = Store(str(tmp_path / "jobs.db"))
    try:
        store.create_ingest_job("j1", "doc1", "default", None, "a.txt", "txt",
                                str(tmp_path / "a.txt"), "hash")
        claimed = store.claim_next_ingest_job()
        assert claimed["id"] == "j1" and claimed["status"] == "processing"
        assert store.requeue_stuck_ingest_jobs() == 1
        assert store.get_ingest_job("j1")["status"] == "queued"
        again = store.claim_next_ingest_job()
        assert again["id"] == "j1" and again["attempts"] == 2
    finally:
        store.close()
