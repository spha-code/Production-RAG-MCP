import os
import io
import json
import re
import uuid
import hashlib
import shutil
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime, UTC

from fastapi import APIRouter, File, Form, UploadFile, HTTPException, BackgroundTasks, Request
from fastapi.responses import FileResponse
import pandas as pd
from pypdf import PdfReader
from docx import Document
import chardet

from backend import audit, auth, semantic_cache, security, storage
from backend.agents import agent_of_document
from fastapi import Depends
from fastapi.concurrency import run_in_threadpool
from backend.chunking import CHUNKER_VERSION, chunk_document
from backend.hybrid import keyword_index

router = APIRouter(tags=["upload"])

SUPPORTED_EXTENSIONS = {'.txt', '.md', '.pdf', '.docx', '.csv', '.xlsx', '.pptx', '.html', '.htm'}
DOCUMENTS_DIR = "documents"
os.makedirs(DOCUMENTS_DIR, exist_ok=True)

# In-memory registry (rebuilt from disk on startup in a real production app)
documents_metadata = {}

# ------------------------------------------------------------------
# Text Extractors
# ------------------------------------------------------------------
def detect_file_encoding(file_path: str) -> str:
    with open(file_path, 'rb') as f:
        return chardet.detect(f.read())['encoding'] or 'utf-8'

# Pages with less text than this are treated as scanned/image-only and OCR'd.
OCR_MIN_CHARS = 20


def _pdf_page_texts(file_path: str) -> List[str]:
    try:
        return [page.extract_text() or "" for page in PdfReader(file_path).pages]
    except Exception as e:
        raise HTTPException(400, f"PDF extraction failed: {e}")


def ocr_pdf_page(file_path: str, page_index: int) -> str:
    """OCR one scanned PDF page. Needs PyMuPDF (render) + pytesseract + the
    tesseract binary; returns "" (silently skipping OCR) when unavailable."""
    try:
        try:
            import pymupdf as fitz        # PyMuPDF >= 1.24
        except ImportError:
            import fitz
        import pytesseract
        from PIL import Image
        with fitz.open(file_path) as doc:
            page = doc.load_page(page_index)
            pix = page.get_pixmap(dpi=200)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def extract_pages_from_pdf(file_path: str) -> List[str]:
    pages = _pdf_page_texts(file_path)
    if not pages:
        return [""]
    out = []
    for index, text in enumerate(pages):
        if len(text.strip()) < OCR_MIN_CHARS:
            ocr = ocr_pdf_page(file_path, index)
            if ocr:
                text = "\n".join(part for part in (text.strip(), ocr.strip()) if part)
        out.append(text)
    return out

def extract_text_from_pdf(file_path: str) -> str:
    return "\n".join(extract_pages_from_pdf(file_path)).strip()

def extract_text_from_docx(file_path: str) -> str:
    try:
        return "\n".join(p.text for p in Document(file_path).paragraphs)
    except Exception as e:
        raise HTTPException(400, f"DOCX extraction failed: {e}")

def extract_text_from_csv(file_path: str) -> str:
    encoding = detect_file_encoding(file_path)
    df = pd.read_csv(file_path, encoding=encoding)
    lines = [f"CSV with {len(df)} rows × {len(df.columns)} cols",
             "Columns: " + ", ".join(df.columns)]
    for i, row in df.head(3).iterrows():
        lines.append(f"Row {i+1}: " + " | ".join(f"{k}:{v}" for k, v in row.items()))
    return "\n".join(lines)

def extract_text_from_xlsx(file_path: str) -> str:
    try:
        sheets = pd.read_excel(file_path, sheet_name=None)      # all sheets (openpyxl)
    except Exception as e:
        raise HTTPException(400, f"XLSX extraction failed: {e}")
    parts = []
    for name, frame in sheets.items():
        parts.append(f"## Sheet: {name}")
        parts.append(frame.fillna("").to_string(index=False))
    return "\n".join(parts)

def extract_text_from_pptx(file_path: str) -> str:
    try:
        from pptx import Presentation
        prs = Presentation(file_path)
    except Exception as e:
        raise HTTPException(400, f"PPTX extraction failed: {e}")
    parts = []
    for number, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    texts.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    texts.append(" | ".join(cell.text.strip() for cell in row.cells))
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    texts.append(f"[Notes] {notes}")
        except Exception:
            pass
        if texts:
            parts.append(f"## Slide {number}\n" + "\n".join(texts))
    return "\n\n".join(parts)

def extract_text_from_html(file_path: str) -> str:
    from lxml import html as lxml_html
    raw = Path(file_path).read_text(encoding=detect_file_encoding(file_path), errors="replace")
    raw = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    try:
        root = lxml_html.fromstring(raw)
        text = root.text_content()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)

def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, encoding=detect_file_encoding(file_path)) as f:
        return f.read()

# ------------------------------------------------------------------
# Core Processor
# ------------------------------------------------------------------
def extract_text(file_path: str, file_type: str) -> str:
    """Extract text from a supported file type."""
    extract_map = {
        'pdf':  extract_text_from_pdf,
        'docx': extract_text_from_docx,
        'csv':  extract_text_from_csv,
        'xlsx': extract_text_from_xlsx,
        'pptx': extract_text_from_pptx,
        'html': extract_text_from_html,
        'htm':  extract_text_from_html,
        'txt':  extract_text_from_txt,
        'md':   extract_text_from_txt,
    }

    if file_type not in extract_map:
        raise HTTPException(400, f"No extractor for {file_type}")

    return extract_map[file_type](file_path)

def process_document(file_path: str, filename: str, file_type: str,
                     chunk_size: int = 1000, chunk_overlap: int = 200) -> Dict[str, Any]:
    # PDFs keep their pages so each chunk knows where it came from.
    pages = extract_pages_from_pdf(file_path) if file_type == "pdf" else [extract_text(file_path, file_type)]
    text = "\n".join(pages).strip()
    if not text:
        raise HTTPException(400, "No text extracted from file")

    pieces = chunk_document(pages, Path(filename).stem, chunk_size, chunk_overlap)
    chunks = [c["text"] for c in pieces]
    return {
        "document_id": str(uuid.uuid4()),
        "filename": filename,
        "file_type": file_type,
        "text_hash": hashlib.md5(text.encode()).hexdigest(),
        "total_chars": len(text),
        "total_chunks": len(chunks),
        "chunks": chunks,
        "chunk_metas": [chunk_metadata(c) for c in pieces],
        "chunker_version": CHUNKER_VERSION,
        # Display metadata: real title, opening snippet, section, page count.
        "title": pdf_meta_title(file_path) if file_type == "pdf" else None,
        "preview": preview_snippet(text),
        "section": (pieces[0].get("section") if pieces else None) or None,
        "page_count": len(pages) if file_type == "pdf" else None,
    }


def chunk_metadata(piece: Dict[str, Any]) -> Dict[str, Any]:
    """Per-chunk Chroma metadata (Chroma rejects None values, so they are left out)."""
    return {k: piece[k] for k in ("section", "page_start", "page_end") if piece.get(k) not in (None, "")}

# ------------------------------------------------------------------
# Title / snippet enrichment (what the UI shows instead of the filename)
# ------------------------------------------------------------------
PREVIEW_CHARS = 180

def clean_text(text: str) -> str:
    return " ".join(text.split())

def preview_snippet(text: str) -> str:
    """First ~PREVIEW_CHARS characters, whitespace flattened."""
    snippet = clean_text(text)[:PREVIEW_CHARS]
    return snippet + ("…" if len(text) > PREVIEW_CHARS else "")

def pdf_meta_title(file_path: str) -> str | None:
    """The title embedded in the PDF metadata, if any.

    Too-short values ("label", "Pharmacological") are junk from sloppy
    producers, so anything under 10 characters is ignored.
    """
    try:
        info = PdfReader(file_path).metadata or {}
        title = clean_text(str(info.get("/Title") or ""))
        return title if len(title) >= 10 else None
    except Exception:
        return None

def first_heading(text: str) -> str | None:
    """First markdown heading line, if any."""
    for line in text.splitlines():
        if line.strip().startswith("#"):
            return clean_text(line.lstrip("#").strip()) or None
    return None

def guess_title(text: str, file_type: str) -> str:
    """Human title of a document: metadata/heading first, first line as fallback."""
    if file_type == "md":
        heading = first_heading(text)
        if heading:
            return heading[:120]
    for line in text.splitlines():
        candidate = clean_text(line)
        if len(candidate) >= 15:      # skip page numbers / stray marks
            return candidate[:120]
    return clean_text(text)[:120] or "Untitled"

def enrich_document_meta(doc_meta: Dict[str, Any]) -> None:
    """Fill title/preview/section/page_count from the stored original, in place.

    Called at upload time and lazily by /documents for older documents that
    predate these fields. Never raises: the library must load even if the
    original file is gone or unreadable.
    """
    if doc_meta.get("title") and doc_meta.get("preview"):
        return
    path_value = doc_meta.get("original_path")
    if not path_value:
        return
    try:
        docstore = storage.get_storage()
        if not docstore.exists(path_value):
            return
        local_path = docstore.materialize(path_value)
    except Exception:
        return
    file_type = doc_meta.get("file_type") or Path(path_value).suffix[1:]
    try:
        text = extract_text(str(local_path), file_type)
    except Exception:
        return
    if not text.strip():
        return
    doc_meta.setdefault("title", pdf_meta_title(str(local_path)) if file_type == "pdf" else None)
    if not doc_meta.get("title"):
        doc_meta["title"] = guess_title(text, file_type)
    doc_meta.setdefault("preview", preview_snippet(text))
    if file_type == "pdf":
        try:
            doc_meta.setdefault("page_count", len(PdfReader(str(local_path)).pages))
        except Exception:
            pass

# ------------------------------------------------------------------
# ChromaDB Storage Helpers
# ------------------------------------------------------------------
class IngestCancelled(Exception):
    """Raised inside the embedding loop when a job was cancelled."""


def store_document_chunks(fastapi_app, document_id: str, chunks: List[str], metadata: Dict[str, Any],
                          chunk_metas: List[Dict[str, Any]] | None = None,
                          progress=None, cancelled=None):
    """Embed and store a document's chunks in batches (called by the ingestion
    worker; progress(fraction) reports embedding progress and cancelled() lets a
    cancel request stop between batches)."""
    # 1. Prepare flat metadata for ChromaDB
    # Copy so the in-memory document metadata keeps its custom_metadata
    metadata = dict(metadata)
    custom_meta = metadata.pop("custom_metadata", {})

    # Merge them into a single flat dict. doc_id/file match what startup
    # re-indexing writes and what /chat filters on. None values are dropped
    # (e.g. page_count of a text file) because Chroma rejects them, as are
    # nested dicts/lists (only str/int/float/bool are allowed).
    flat_metadata = {k: v for k, v in {**metadata, **custom_meta,
                     "doc_id": document_id, "file": metadata.get("filename", "")}.items()
                     if v is not None and isinstance(v, (str, int, float, bool))}

    total = len(chunks)
    batch_size = 32
    for start in range(0, total, batch_size):
        if cancelled and cancelled():
            raise IngestCancelled()
        stop = min(start + batch_size, total)
        batch = chunks[start:stop]
        ids = [f"{document_id}_{i}" for i in range(start, stop)]
        embs = fastapi_app.state.encoder.encode(batch).tolist()
        fastapi_app.state.collection.upsert(
            documents=batch,
            embeddings=embs,
            ids=ids,
            metadatas=[{**flat_metadata, **(chunk_metas[i] if chunk_metas else {}), "chunk_idx": i}
                       for i in range(start, stop)]
        )
        if progress:
            progress(stop / max(1, total))
    keyword_index.invalidate()

    # 2. Existing cached answers stay valid: the new document is additional
    #    knowledge, it does not change what the other documents say.
# ------------------------------------------------------------------
# Background & Startup Helpers
# ------------------------------------------------------------------
def process_document_sync(
    file_path: str,
    filename: str,
    file_type: str,
    chunk_size: int,
    chunk_overlap: int
) -> Dict[str, Any]:
    """
    Wrapper for process_document used by app.py during startup re-indexing.
    """
    return process_document(file_path, filename, file_type, chunk_size, chunk_overlap)
def find_duplicate(text_hash: str, visible: Dict[str, Dict[str, Any]] | None = None) -> Dict[str, Any] | None:
    """Return the already uploaded document with the same text, if any.

    `visible` limits the comparison to documents the uploader may see (their
    workspace and ACLs), so duplicates never reveal private documents."""
    for meta in (documents_metadata if visible is None else visible).values():
        if meta.get("text_hash") == text_hash:
            return meta
    return None
# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@router.post("/", dependencies=[Depends(security.limit_upload)])
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    metadata: str = Form('{}'),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    workspace_id: str = Form(""),
    visibility: str = Form("workspace"),
):
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    # Who is uploading, into which workspace, and may they add documents there?
    actor = auth.require_actor(request)
    workspace_id, role = auth.resolve_workspace(request.app.state.store, actor, workspace_id or None)
    if not auth.can_edit(role, actor):
        raise HTTPException(403, "Editor role required to upload documents in this workspace")
    if visibility not in ("workspace", "private"):
        raise HTTPException(400, "visibility must be 'workspace' or 'private'")
    visible = auth.visible_documents(actor, workspace_id, role, documents_metadata)
        
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported extension. Allowed: {SUPPORTED_EXTENSIONS}")

    # Custom metadata: a flat JSON object of short strings, numbers or booleans.
    try:
        custom = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError:
        raise HTTPException(400, "metadata must be valid JSON")
    if not isinstance(custom, dict) or len(custom) > 20 or not all(
            isinstance(k, str) and len(k) <= 64 and isinstance(v, (str, int, float, bool))
            and len(str(v)) <= 500 for k, v in custom.items()):
        raise HTTPException(400, "metadata must be a flat JSON object (max 20 keys, short values)")

    content = await file.read(security.max_upload_bytes() + 1)
    if len(content) > security.max_upload_bytes():
        raise HTTPException(413, f"File too large: at most {security.max_upload_bytes() // (1024 * 1024)} MB")

    # Guardrail: same bytes = same document, whatever the file is called. The
    # raw-content hash is available immediately, so duplicates still get a fast
    # 409 without waiting for extraction/indexing.
    content_hash = hashlib.sha256(content).hexdigest()
    existing = next((m for m in visible.values() if m.get("content_hash") == content_hash), None)
    if existing:
        raise HTTPException(409, {
            "message": f"Already uploaded as '{existing['filename']}'",
            "document_id": existing["document_id"],
            "filename": existing["filename"],
        })
    # Also catch a duplicate whose first upload is still queued/processing.
    store = request.app.state.store
    pending_duplicate = next(
        (job for job in store.list_ingest_jobs(active_only=True, workspace_id=workspace_id, limit=500)
         if job.get("content_hash") == content_hash), None)
    if pending_duplicate:
        raise HTTPException(409, {
            "message": f"Already uploaded as '{pending_duplicate['filename']}'",
            "document_id": pending_duplicate["document_id"],
            "filename": pending_duplicate["filename"],
        })

    doc_id = str(uuid.uuid4())
    # Store the original through the storage backend (local documents/ or S3/MinIO).
    original_path = storage.get_storage().write_bytes(f"{doc_id}/original{ext}", content)
    file_type = ext[1:] # remove the dot

    # Extraction, chunking, duplicate check and embedding happen in the
    # background ingestion worker; the request returns a job the client can poll.
    job = request.app.state.ingest.submit(
        request.app.state.store,
        document_id=doc_id, workspace_id=workspace_id, user_id=actor.get("id"),
        filename=file.filename, file_type=file_type, original_path=str(original_path),
        content_hash=content_hash, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        options={"custom_metadata": custom, "visibility": visibility, "file_size": len(content),
                 "upload_time": datetime.now(UTC).isoformat()},
    )
    audit.log(request.app.state.store, actor, "doc.upload", target=doc_id,
              detail={"filename": file.filename, "visibility": visibility, "job_id": job["id"]},
              workspace_id=workspace_id)

    return {
        "status": "queued",
        "job_id": job["id"],
        "document_id": doc_id,
        "filename": file.filename,
        "file_type": file_type,
        "message": "Document queued for indexing",
        "document_url": f"/upload/documents/{doc_id}/download",
    }


# ---------- ingestion jobs (Phase 1 · PR 1) ----------
def _job_access(request: Request, job_id: str, write: bool = False):
    actor = auth.require_actor(request)
    store = request.app.state.store
    job = store.get_ingest_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if actor.get("is_platform_admin"):
        return actor, job, "owner"
    membership = store.get_membership(job["workspace_id"], actor["id"]) if actor.get("id") else None
    if not membership:
        raise HTTPException(404, "Job not found")
    if write and not auth.can_edit(membership["role"], actor):
        raise HTTPException(403, "Editor role required")
    return actor, job, membership["role"]


@router.get("/jobs")
def list_jobs(request: Request, workspace_id: str | None = None, status: str | None = None,
              active: bool = False, limit: int = 50):
    actor = auth.require_actor(request)
    store = request.app.state.store
    limit = min(max(int(limit), 1), 200)
    if workspace_id:
        ws_id, _ = auth.resolve_workspace(store, actor, workspace_id)
        return store.list_ingest_jobs(status=status, workspace_id=ws_id, active_only=active, limit=limit)
    if actor.get("is_platform_admin"):
        return store.list_ingest_jobs(status=status, active_only=active, limit=limit)
    ws_id, _ = auth.resolve_workspace(store, actor, None)
    return store.list_ingest_jobs(status=status, workspace_id=ws_id, active_only=active, limit=limit)


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str):
    _, job, _ = _job_access(request, job_id)
    return job


@router.post("/jobs/{job_id}/retry")
def retry_job(request: Request, job_id: str):
    actor, job, _ = _job_access(request, job_id, write=True)
    store = request.app.state.store
    if job["status"] not in ("failed", "cancelled"):
        raise HTTPException(400, "Only failed or cancelled jobs can be retried")
    if not storage.get_storage().exists(job["original_path"]):
        raise HTTPException(400, "The uploaded file is no longer in storage; upload it again")
    updated = store.retry_ingest_job(job_id)
    request.app.state.ingest.notify()
    audit.log(store, actor, "doc.retry", target=job["document_id"],
              detail={"job_id": job_id, "filename": job["filename"]}, workspace_id=job["workspace_id"])
    return updated


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str):
    actor, job, _ = _job_access(request, job_id, write=True)
    store = request.app.state.store
    if job["status"] in store.INGEST_DONE:
        raise HTTPException(400, "This job has already finished")
    updated = store.cancel_ingest_job(job_id)
    if updated and updated["status"] == "cancelled":
        # Queued job cancelled before the worker picked it up: remove the file.
        storage.get_storage().delete_prefix(job["document_id"])
    audit.log(store, actor, "doc.cancel", target=job["document_id"],
              detail={"job_id": job_id, "filename": job["filename"]}, workspace_id=job["workspace_id"])
    return updated


@router.get("/documents")
def list_documents(request: Request, workspace_id: str | None = None):
    actor = auth.require_actor(request)
    ws_id, role = auth.resolve_workspace(request.app.state.store, actor, workspace_id)
    visible = auth.visible_documents(actor, ws_id, role, documents_metadata)
    agents = getattr(request.app.state, "agents", None)
    docstore = storage.get_storage()
    docs = []
    for doc_id, meta in visible.items():
        if not meta.get("title"):
            enrich_document_meta(meta)   # fills title/preview/page_count for older uploads
            meta_key = f"{doc_id}/meta.json"
            if meta.get("title") and docstore.exists(meta_key):
                docstore.write_text(meta_key, json.dumps(meta, indent=2))  # persist once, not every call
        entry = dict(meta)
        if agents:
            entry["agent"] = agent_of_document(meta, agents)
        docs.append(entry)
    return {"total_documents": len(docs), "documents": docs}

@router.get("/documents/{document_id}")
def get_document(document_id: str, request: Request):
    actor = auth.require_actor(request)
    meta, _, _ = auth.document_access(request.app.state.store, actor, document_id, documents_metadata)
    return meta

@router.get("/documents/{document_id}/text")
def get_document_text(document_id: str, request: Request):
    actor = auth.require_actor(request)
    doc_info, _, _ = auth.document_access(request.app.state.store, actor, document_id, documents_metadata)

    original_path_value = doc_info.get("original_path")
    if not original_path_value:
        raise HTTPException(404, "Document file not found")

    docstore = storage.get_storage()
    try:
        if not docstore.exists(original_path_value):
            raise HTTPException(404, "Document file not found")
        original_path = docstore.materialize(original_path_value)
    except FileNotFoundError:
        raise HTTPException(404, "Document file not found")

    file_type = doc_info.get("file_type") or Path(original_path_value).suffix[1:]
    try:
        text = extract_text(str(original_path), file_type)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Text extraction failed: {exc}")

    return {
        "document_id": document_id,
        "filename": doc_info.get("filename"),
        "text": text,
    }

def remove_document(app, document_id: str) -> bool:
    """Delete a document's folder, chunks, cached answers and metadata entry.
    Shared by the DELETE route and connector sync (stale pages)."""
    doc_info = documents_metadata.get(document_id)
    if not doc_info:
        return False
    try:
        storage.get_storage().delete_prefix(document_id)    # local folder or S3 objects
    except Exception as exc:
        print(f"⚠️ Could not delete stored files for {document_id}: {type(exc).__name__}: {exc}")
    try:
        app.state.collection.delete(where={"doc_id": document_id})
    except Exception as exc:
        print(f"⚠️ Could not delete chunks for {document_id}: {exc}")
    try:
        keyword_index.invalidate()
    except Exception:
        pass
    try:
        semantic_cache.forget_documents(app.state.cache, {document_id})
    except Exception:
        pass
    documents_metadata.pop(document_id, None)
    try:
        app.state.store.delete_ingest_jobs_for_document(document_id)
    except Exception:
        pass
    return True


@router.delete("/documents/{document_id}")
def delete_document(document_id: str, request: Request):
    actor = auth.require_actor(request)
    doc_info, ws_id, _ = auth.document_access(request.app.state.store, actor, document_id,
                                              documents_metadata, admin=True)
    remove_document(request.app, document_id)
    audit.log(request.app.state.store, actor, "doc.delete", target=document_id,
              detail={"filename": doc_info.get("filename")}, workspace_id=ws_id)
    return {"status": "success", "message": "Document deleted from disk and index"}

@router.get("/supported-types")
def supported_types():
    return {
        "supported_extensions": list(SUPPORTED_EXTENSIONS),
        "formats": {e[1:]: e.upper() for e in SUPPORTED_EXTENSIONS}
    }