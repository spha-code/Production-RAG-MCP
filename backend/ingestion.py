# backend/ingestion.py - background ingestion pipeline (Phase 1 · PR 1)
"""Uploads only save the file and enqueue an ingest job in SQLite; worker
threads inside the backend process extract, chunk, embed and index documents.

- Jobs report stage/progress and survive restarts: a job left in 'processing'
  is requeued at startup. Queued jobs are picked up in creation order.
- Failures mark the job 'failed' with the error message; the original file is
  kept so the job can be retried (`POST /upload/jobs/{id}/retry`).
- Cancellation is honoured between embedding batches; partial chunks are
  removed and the queued file is deleted.
- Same-bytes duplicates are rejected synchronously at upload time (content
  hash); the worker still checks the extracted-text hash for the rare case of a
  different file with identical text.
"""
import os
import threading
import time
import traceback
import uuid

from backend import metrics, storage


class DuplicateDocument(Exception):
    """Extracted text matches a document already in the workspace."""


class IngestionWorker:
    def __init__(self, app, workers: int | None = None):
        self.app = app
        self.workers = workers if workers is not None else int(os.getenv("INGEST_WORKERS", "1") or 1)
        self._stop = threading.Event()
        self._wake = threading.Condition()
        self._threads: list[threading.Thread] = []

    # ---------- lifecycle ----------
    def start(self) -> None:
        self._stop.clear()                    # allow start() after stop()
        requeued = self.app.state.store.requeue_stuck_ingest_jobs()
        if requeued:
            print(f"🔁 Requeued {requeued} interrupted ingestion job(s)")
        for index in range(max(1, self.workers)):
            thread = threading.Thread(target=self._loop, name=f"ingest-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        for thread in self._threads:
            thread.join(timeout=5)
        self._threads = []

    def notify(self) -> None:
        with self._wake:
            self._wake.notify_all()

    def submit(self, store, *, document_id: str, workspace_id: str, user_id, filename: str,
               file_type: str, original_path: str, content_hash: str,
               chunk_size: int = 1000, chunk_overlap: int = 200, options: dict | None = None) -> dict:
        job = store.create_ingest_job(str(uuid.uuid4()), document_id, workspace_id, user_id,
                                      filename, file_type, original_path, content_hash,
                                      chunk_size=chunk_size, chunk_overlap=chunk_overlap, options=options)
        self.notify()
        return job

    # ---------- worker loop ----------
    def _loop(self) -> None:
        store = self.app.state.store
        while not self._stop.is_set():
            job = None
            try:
                job = store.claim_next_ingest_job()
            except Exception as exc:              # DB hiccup: keep the worker alive
                print(f"⚠️ Ingest claim failed: {type(exc).__name__}: {exc}")
            if job is None:
                with self._wake:
                    self._wake.wait(timeout=0.5)
                continue
            try:
                self._run_job(job)
            except Exception as exc:              # never let one job kill the worker
                print(f"❌ Ingestion worker error: {type(exc).__name__}: {exc}")
                traceback.print_exc()

    def _is_cancelled(self, store, job_id: str) -> bool:
        current = store.get_ingest_job(job_id)
        return bool(current and current.get("cancel_requested"))

    def _cleanup_document(self, doc_id: str) -> None:
        from backend.routes import upload as up
        up.documents_metadata.pop(doc_id, None)
        try:
            self.app.state.collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass
        try:
            up.keyword_index.invalidate()
        except Exception:
            pass
        try:
            from backend import semantic_cache
            semantic_cache.forget_documents(self.app.state.cache, {doc_id})
        except Exception:
            pass

    def _run_job(self, job: dict) -> None:
        from backend.routes import upload as up

        store = self.app.state.store
        job_id, doc_id = job["id"], job["document_id"]
        original_ref = job["original_path"]
        docstore = storage.get_storage()
        options = job.get("options") or {}
        started = time.time()

        try:
            if self._is_cancelled(store, job_id):
                raise up.IngestCancelled()
            store.update_ingest_job(job_id, stage="extracting", progress=5)
            # Local backend: the file itself. S3: download from the bucket on
            # first use (or after a restart) into the local documents/ cache.
            original_path = docstore.materialize(original_ref)
            result = up.process_document(str(original_path), job["filename"], job["file_type"],
                                         chunk_size=int(job.get("chunk_size") or 1000),
                                         chunk_overlap=int(job.get("chunk_overlap") or 200))
            if not result or not result.get("chunks"):
                raise ValueError("No text could be extracted from this file")

            # Text-level duplicate check inside the job's workspace.
            workspace = job.get("workspace_id") or "default"
            siblings = {k: v for k, v in up.documents_metadata.items()
                        if (v.get("workspace_id") or "default") == workspace}
            existing = up.find_duplicate(result["text_hash"], siblings)
            if existing and existing.get("document_id") != doc_id:
                raise DuplicateDocument(existing)

            if self._is_cancelled(store, job_id):
                raise up.IngestCancelled()

            doc_meta = {
                "document_id": doc_id,
                "filename": job["filename"],
                "file_type": job["file_type"],
                "file_size": options.get("file_size"),
                "upload_time": options.get("upload_time"),
                "original_path": original_ref,
                "total_chunks": result["total_chunks"],
                "text_hash": result["text_hash"],
                "content_hash": job.get("content_hash"),
                "chunker_version": result["chunker_version"],
                "custom_metadata": options.get("custom_metadata") or {},
                # What the library shows: real title, opening snippet, first section, page count.
                "title": result["title"],
                "preview": result["preview"],
                "section": result["section"],
                "page_count": result["page_count"],
                # Workspace ownership + ACL: "workspace" = all members, "private" = uploader + admins.
                "workspace_id": workspace,
                "uploaded_by": job.get("user_id"),
                "visibility": options.get("visibility") or "workspace",
                # Connector-synced pages carry their source URL / connector.
                **({"source_url": options["source_url"]} if options.get("source_url") else {}),
                **({"connector_id": options["connector_id"]} if options.get("connector_id") else {}),
                **({"connector_name": options["connector_name"]} if options.get("connector_name") else {}),
            }
            store.update_ingest_job(job_id, stage="embedding", progress=35)

            def progress(fraction: float) -> None:
                store.update_ingest_job(job_id, stage="embedding", progress=round(35 + 60 * fraction, 1))

            up.store_document_chunks(self.app, doc_id, result["chunks"], doc_meta, result["chunk_metas"],
                                     progress=progress,
                                     cancelled=lambda: self._is_cancelled(store, job_id))
            if self._is_cancelled(store, job_id):
                raise up.IngestCancelled()

            docstore.write_text(f"{doc_id}/meta.json", json_dumps(doc_meta))
            up.documents_metadata[doc_id] = doc_meta
            store.update_ingest_job(
                job_id, status="ready", stage="ready", progress=100, error=None,
                finished_at=time.time(),
                result={"total_chunks": result["total_chunks"], "title": result["title"],
                        "duration_ms": round((time.time() - started) * 1000)})
            metrics.INGEST_JOBS.labels("ready").inc()

        except up.IngestCancelled:
            self._cleanup_document(doc_id)
            docstore.delete_prefix(doc_id)
            store.update_ingest_job(job_id, status="cancelled", stage="cancelled",
                                    finished_at=time.time(), error=None, result={"cancelled": True})
            metrics.INGEST_JOBS.labels("cancelled").inc()

        except DuplicateDocument as dup:
            details = dup.args[0] if dup.args else {}
            docstore.delete_prefix(doc_id)
            store.update_ingest_job(
                job_id, status="failed", stage="failed", finished_at=time.time(),
                error=f"Already uploaded as '{details.get('filename')}'",
                result={"duplicate_of": details.get("document_id"), "filename": details.get("filename")})
            metrics.INGEST_JOBS.labels("failed").inc()

        except Exception as exc:
            # Keep the original file for retry; remove anything partially indexed.
            self._cleanup_document(doc_id)
            try:
                from fastapi import HTTPException as HTTPExc
                message = str(exc.detail) if isinstance(exc, HTTPExc) else f"{type(exc).__name__}: {str(exc)[:300]}"
            except Exception:
                message = f"{type(exc).__name__}: {str(exc)[:300]}"
            store.update_ingest_job(job_id, status="failed", stage="failed",
                                    finished_at=time.time(), error=message,
                                    result={"attempts": int(job.get("attempts") or 0)})
            metrics.INGEST_JOBS.labels("failed").inc()
            traceback.print_exc()


def json_dumps(value) -> str:
    import json
    return json.dumps(value, indent=2)
