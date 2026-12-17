import os
import json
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

from backend import audit, auth, semantic_cache, security
from backend.agents import agent_of_document
from fastapi import Depends
from fastapi.concurrency import run_in_threadpool
from backend.chunking import CHUNKER_VERSION, chunk_document
from backend.hybrid import keyword_index

router = APIRouter(tags=["upload"])

SUPPORTED_EXTENSIONS = {'.txt', '.md', '.pdf', '.docx', '.csv'}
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

def extract_pages_from_pdf(file_path: str) -> List[str]:
    try:
        return [page.extract_text() or "" for page in PdfReader(file_path).pages]
    except Exception as e:
        raise HTTPException(400, f"PDF extraction failed: {e}")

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
        'txt':  extract_text_from_txt,
        'md':   extract_text_from_txt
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
    if not path_value or not Path(path_value).exists():
        return
    file_type = doc_meta.get("file_type") or Path(path_value).suffix[1:]
    try:
        text = extract_text(str(path_value), file_type)
    except Exception:
        return
    if not text.strip():
        return
    doc_meta.setdefault("title", pdf_meta_title(path_value) if file_type == "pdf" else None)
    if not doc_meta.get("title"):
        doc_meta["title"] = guess_title(text, file_type)
    doc_meta.setdefault("preview", preview_snippet(text))
    if file_type == "pdf":
        try:
            doc_meta.setdefault("page_count", len(PdfReader(path_value).pages))
        except Exception:
            pass

# ------------------------------------------------------------------
# ChromaDB Storage Helpers
# ------------------------------------------------------------------
def store_document_chunks(fastapi_app, document_id: str, chunks: List[str], metadata: Dict[str, Any],
                          chunk_metas: List[Dict[str, Any]] | None = None):
    """
    Background task to embed and store chunks.
    `fastapi_app` is the running app (request.app), passed in by the route.
    """
    # 1. Prepare flat metadata for ChromaDB
    # Copy so the in-memory document metadata keeps its custom_metadata
    metadata = dict(metadata)
    custom_meta = metadata.pop("custom_metadata", {})

    # Merge them into a single flat dict. doc_id/file match what startup
    # re-indexing writes and what /chat filters on. None values are dropped
    # (e.g. page_count of a text file) because Chroma rejects them.
    flat_metadata = {k: v for k, v in {**metadata, **custom_meta,
                     "doc_id": document_id, "file": metadata.get("filename", "")}.items()
                     if v is not None}

    ids = [f"{document_id}_{i}" for i in range(len(chunks))]
    embs = fastapi_app.state.encoder.encode(chunks).tolist()

    # 2. Use the flattened metadata
    fastapi_app.state.collection.upsert(
        documents=chunks,
        embeddings=embs,
        ids=ids,
        metadatas=[{**flat_metadata, **(chunk_metas[i] if chunk_metas else {}), "chunk_idx": i}
                   for i in range(len(chunks))]
    )
    keyword_index.invalidate()

    # 3. Existing cached answers stay valid: the new document is additional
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
    background_tasks: BackgroundTasks,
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

    doc_id = str(uuid.uuid4())
    doc_folder = Path(DOCUMENTS_DIR) / doc_id
    doc_folder.mkdir(parents=True, exist_ok=True)
    original_path = doc_folder / f"original{ext}"

    content = await file.read(security.max_upload_bytes() + 1)
    if len(content) > security.max_upload_bytes():
        shutil.rmtree(doc_folder, ignore_errors=True)
        raise HTTPException(413, f"File too large: at most {security.max_upload_bytes() // (1024 * 1024)} MB")
    original_path.write_bytes(content)

    file_type = ext[1:] # remove the dot
    try:
        # PDF parsing is slow and blocking: run it in a worker thread so other
        # requests (chat, health) keep being served meanwhile.
        result = await run_in_threadpool(process_document, str(original_path), file.filename,
                                         file_type, chunk_size, chunk_overlap)
    except Exception:
        shutil.rmtree(doc_folder, ignore_errors=True)
        raise

    # Guardrail: same extracted text = same document, whatever the file is called.
    existing = find_duplicate(result["text_hash"], visible)
    if existing:
        shutil.rmtree(doc_folder, ignore_errors=True)
        raise HTTPException(409, {
            "message": f"Already uploaded as '{existing['filename']}'",
            "document_id": existing["document_id"],
            "filename": existing["filename"],
        })

    doc_meta = {
        "document_id": doc_id,
        "filename": file.filename,
        "file_type": file_type,
        "file_size": len(content),
        "upload_time": datetime.now(UTC).isoformat(), # Modernized UTC call
        "original_path": str(original_path),
        "total_chunks": result["total_chunks"],
        "text_hash": result["text_hash"],
        "chunker_version": result["chunker_version"],
        "custom_metadata": custom,
        # What the library shows: real title, opening snippet, first section, page count.
        "title": result["title"],
        "preview": result["preview"],
        "section": result["section"],
        "page_count": result["page_count"],
        # Workspace ownership + ACL: "workspace" = all members, "private" = uploader + admins.
        "workspace_id": workspace_id,
        "uploaded_by": actor.get("id"),
        "visibility": visibility,
    }
    
    documents_metadata[doc_id] = doc_meta
    (doc_folder / "meta.json").write_text(json.dumps(doc_meta, indent=2))

    # Trigger indexing in the background
    background_tasks.add_task(store_document_chunks, request.app, doc_id, result["chunks"], doc_meta,
                              result["chunk_metas"])
    audit.log(request.app.state.store, actor, "doc.upload", target=doc_id,
              detail={"filename": file.filename, "visibility": visibility,
                      "chunks": result["total_chunks"]},
              workspace_id=workspace_id)

    return {
        "status": "success",
        "document_id": doc_id,
        "filename": file.filename,
        "file_type": file_type,
        "total_chunks": result["total_chunks"],
        "message": "Document uploaded and indexing started",
        "document_url": f"/upload/documents/{doc_id}/download"
    }

@router.get("/documents")
def list_documents(request: Request, workspace_id: str | None = None):
    actor = auth.require_actor(request)
    ws_id, role = auth.resolve_workspace(request.app.state.store, actor, workspace_id)
    visible = auth.visible_documents(actor, ws_id, role, documents_metadata)
    agents = getattr(request.app.state, "agents", None)
    docs = []
    for doc_id, meta in visible.items():
        if not meta.get("title"):
            enrich_document_meta(meta)   # fills title/preview/page_count for older uploads
            meta_file = Path(DOCUMENTS_DIR) / doc_id / "meta.json"
            if meta.get("title") and meta_file.exists():
                meta_file.write_text(json.dumps(meta, indent=2))  # persist once, not every call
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

    original_path = Path(original_path_value)
    if not original_path.exists():
        raise HTTPException(404, "Document file not found")

    file_type = doc_info.get("file_type") or original_path.suffix[1:]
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

@router.delete("/documents/{document_id}")
def delete_document(document_id: str, request: Request):
    actor = auth.require_actor(request)
    doc_info, ws_id, _ = auth.document_access(request.app.state.store, actor, document_id,
                                              documents_metadata, admin=True)
    folder = Path(doc_info["original_path"]).parent

    if folder.exists():
        shutil.rmtree(folder)

    # Remove its chunks from the search index too, and forget answers that used it
    request.app.state.collection.delete(where={"doc_id": document_id})
    keyword_index.invalidate()
    semantic_cache.forget_documents(request.app.state.cache, {document_id})

    del documents_metadata[document_id]
    audit.log(request.app.state.store, actor, "doc.delete", target=document_id,
              detail={"filename": doc_info.get("filename")}, workspace_id=ws_id)
    return {"status": "success", "message": "Document deleted from disk and index"}

@router.get("/supported-types")
def supported_types():
    return {
        "supported_extensions": list(SUPPORTED_EXTENSIONS),
        "formats": {e[1:]: e.upper() for e in SUPPORTED_EXTENSIONS}
    }