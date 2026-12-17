# tests/test_upload.py
import io

from helpers import wait_for_job, wait_upload
from scripts.bulk_upload import upload_folder

TEXT = b"Ibuprofen typical adult dose is 200-400 mg every 4 to 6 hours."


def upload(client, content=TEXT, name="ibuprofen.txt"):
    files = {"file": (name, io.BytesIO(content), "text/plain")}
    response = client.post("/upload/", files=files, data={"chunk_size": 500, "chunk_overlap": 50})
    wait_upload(client, response)
    return response


def test_upload_text_file(client):
    response = upload(client)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "queued"
    assert data["filename"] == "ibuprofen.txt"
    assert data["job_id"]
    job = wait_for_job(client, data["job_id"])
    assert job["status"] == "ready" and job["progress"] == 100
    assert job["result"]["total_chunks"] == 1
    assert client.get("/upload/documents").json()["total_documents"] == 1


def test_upload_is_searchable_immediately(client, mock_llm):
    """Uploaded chunks reach Chroma (with doc_id) without a restart."""
    upload(client)
    assert client.get("/health").json()["chroma_count"] == 4  # 3 seed + 1

    client.post("/chat", json={"query": "What is the ibuprofen dose?"})
    _, chunks = mock_llm.call_args.args
    assert any("Ibuprofen" in c for c in chunks)


def test_upload_invalidates_a_general_answer_the_new_document_covers(client, mock_llm):
    """A cached 'general' answer must not hide what retrieval can now ground:
    after the upload the question routes to rag mode, so the cache is skipped."""
    first = client.post("/chat", json={"query": "What is the ibuprofen dose?"}).json()
    assert first["mode"] == "general"

    upload(client)

    second = client.post("/chat", json={"query": "What is the ibuprofen dose?"}).json()
    assert second["cached"] is False
    assert second["mode"] == "rag"
    assert mock_llm.call_count == 2


def test_delete_forgets_only_that_documents_cached_answers(client, mock_llm):
    doc_id = upload(client).json()["document_id"]
    client.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1})
    client.delete(f"/upload/documents/{doc_id}")
    client.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1})
    assert mock_llm.call_count == 2  # the answer that used the deleted document is gone


def test_list_and_delete_document(client):
    doc_id = upload(client).json()["document_id"]

    docs = client.get("/upload/documents").json()
    assert docs["total_documents"] == 1

    response = client.delete(f"/upload/documents/{doc_id}")
    assert response.status_code == 200
    assert client.get("/upload/documents").json()["total_documents"] == 0
    assert client.get("/health").json()["chroma_count"] == 3  # chunks removed too


def test_delete_unknown_document(client):
    assert client.delete("/upload/documents/does-not-exist").status_code == 404


def test_upload_unsupported_type(client):
    files = {"file": ("virus.exe", b"fake-executable-content", "application/octet-stream")}
    response = client.post("/upload/", files=files)
    assert response.status_code == 400
    assert "Unsupported extension" in response.json()["detail"]


def test_get_supported_types(client):
    response = client.get("/upload/supported-types")
    assert response.status_code == 200
    extensions = response.json()["supported_extensions"]
    assert ".pdf" in extensions and ".docx" in extensions


def test_bulk_upload_uploads_folder_and_skips_duplicates(client, tmp_path):
    folder = tmp_path / "batch"
    folder.mkdir()
    (folder / "a.txt").write_text("Rosuvastatin is a statin that lowers LDL cholesterol.")
    (folder / "b.md").write_text("The DASH diet is rich in fruits and vegetables.")
    (folder / "a-copy.txt").write_text("Rosuvastatin is a statin that lowers LDL cholesterol.")
    (folder / "notes.xyz").write_text("ignored: unsupported extension")

    report = upload_folder(folder, client.post)
    for job in client.get("/upload/jobs", params={"workspace_id": "default"}).json():
        if job["status"] in ("queued", "processing"):
            wait_for_job(client, job["id"])

    assert report["uploaded"] == ["a-copy.txt", "b.md"]   # sorted: a-copy.txt comes first
    assert report["duplicate"] == ["a.txt"]
    assert report["failed"] == []
    assert client.get("/upload/documents").json()["total_documents"] == 2
