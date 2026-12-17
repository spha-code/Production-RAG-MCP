import hashlib
import os
import secrets
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
import pathlib
import json
import re
import numpy as np

# Module-style imports for Docker compatibility
from backend.gemini_llm import (ask_llm, build_prompt, is_fallback_answer, is_llm_error, last_call,
                                last_usage, LLMError, llm_provider, needs_rewrite, retrieval_mode,
                                rewrite_query, select_chunks, stream_llm)
import queue
import threading
from fastapi.responses import Response, StreamingResponse
from backend import audit, auth, metrics, privacy, reranker, semantic_cache, storage, tools, usage, web_search
from backend.agents import GENERAL, documents_of, load_agents, route
from backend.connectors import ConnectorManager
from backend.ingestion import IngestionWorker
from backend.store import Store
from backend.vector_store import open_vector_store
from backend.tracing import NoTrace, Trace
from backend import security
from fastapi import Depends
from backend.chunking import CHUNKER_VERSION
from backend.hybrid import keyword_index, rrf_merge
from backend.instance_lock import InstanceLock
from backend.routes.upload import process_document_sync, documents_metadata

# Retrieval is two-stage: Chroma returns this many closest chunks, then the
# cross-encoder (backend/reranker.py) re-orders them and keeps the best k that
# score at least RERANK_MIN_SCORE. Vector search always returns *something*;
# the score cutoff is what keeps unrelated excerpts away from Gemini.
RETRIEVAL_CANDIDATES = 20

# Rerank switch, for A/B evaluation. RERANK_ENABLED=false gives the old
# one-stage retrieval: the k closest chunks with cosine distance <= 0.60, no
# cross-encoder (score is None). Read on every request, so tests can flip it.
RETRIEVAL_MAX_DISTANCE = 0.60


def _flag(name: str) -> bool:
    return os.getenv(name, "true").strip().lower() not in ("0", "false", "no", "off")


def prune_old_data(store, reason: str = "startup") -> dict:
    """Retention cleanup: old traces (+ feedback), audit log and usage events."""
    return privacy.run_retention(store, reason)


_sentry_enabled = False


def init_sentry() -> bool:
    """Enable Sentry error reporting when SENTRY_DSN is set (optional)."""
    global _sentry_enabled
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        return False
    try:
        import sentry_sdk
        sentry_sdk.init(dsn=dsn, environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
                        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.0") or 0.0),
                        release=os.getenv("APP_VERSION", app.version))
        _sentry_enabled = True
        print("🛰️ Sentry error reporting enabled")
        return True
    except Exception as exc:
        print(f"⚠️ Sentry not initialised: {type(exc).__name__}: {exc}")
        return False


def capture_exception(exc: BaseException) -> None:
    """Forward an exception to Sentry when it is configured (never raises)."""
    if not _sentry_enabled:
        return
    try:
        import sentry_sdk
        sentry_sdk.capture_exception(exc)
    except Exception:
        pass


_CHROMA_TRANSIENT = ("Error creating hnsw segment reader", "Nothing found on disk")


def chroma_retry(fn, attempts: int = 4, delay: float = 0.2):
    """Retry a Chroma read that hits the known transient "hnsw segment reader:
    Nothing found on disk" race right after a background write; other errors
    propagate immediately."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            text = str(exc)
            if attempt == attempts - 1 or not any(marker in text for marker in _CHROMA_TRANSIENT):
                raise
            time.sleep(delay * (attempt + 1))


def rerank_enabled() -> bool:
    return _flag("RERANK_ENABLED")


# Hybrid switch: HYBRID_ENABLED=false skips the BM25 keyword list. Hybrid only
# applies with the reranker on, which provides the relevance cutoff.
def hybrid_enabled() -> bool:
    return _flag("HYBRID_ENABLED")


# Web search switch: WEB_SEARCH_ENABLED=false answers general questions from
# the model alone, with no DuckDuckGo lookup (backend/web_search.py).
def web_search_enabled() -> bool:
    return _flag("WEB_SEARCH_ENABLED")

# Questions about the collection itself ("which documents do you have?") are
# answered from the document list, not from RAG: the chunks can't know which
# files exist. Patterns are kept narrow so content questions like "which
# documents mention statins?" still go to RAG.
_DOC = r"(documents?|files?|docs|pdfs?)"
LIBRARY_PATTERNS = [
    rf"\b(do you have|are there|have you got) any {_DOC}\b",
    rf"\b(what|which) {_DOC} (do you have|have you got|are (there|stored|uploaded|available)|did i upload)\b",
    rf"\b(list|show)( me)?( all)?( (my|the|your))? {_DOC}\b",
    rf"\bhow many {_DOC}\b",
    r"\bwhat('s| is) in (my|your|the) (documents|library)\b",
]


def is_library_question(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in LIBRARY_PATTERNS)


def library_answer(visible: dict | None = None) -> str:
    docs = list((documents_metadata if visible is None else visible).values())
    if not docs:
        return "No documents are uploaded yet. Upload a file to ask questions about it."
    lines = [f"• {d.get('filename', '?')} ({d.get('total_chunks', '?')} chunks)" for d in docs]
    return f"{len(docs)} document(s) stored:\n" + "\n".join(lines)

# Broad capability questions ("what can you do?", "what do you know?") are
# answered from the agent and document lists, not from RAG: the chunks can't
# describe the assistant itself. Patterns stay narrow — content questions like
# "what do you know about Crestor?" must still go to RAG.
OVERVIEW_PATTERNS = [
    r"\bwhat can you do\b",
    r"\bwhat do you know\b(?!\s+(about|regarding|concerning)\b)",
    r"\bwhat (topics|subjects|areas) (do|can) you\b",
    r"\bwhat are you (good at|capable of|used for)\b",
    r"\bwhat can (i|we) ask (you )?(about|you)\b",
    r"\b(what|which) (kind|type)s? of (questions|topics)\b",
    r"\bhow (can|could) you help\b",
]


def is_overview_question(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in OVERVIEW_PATTERNS)


def overview_answer(agents: dict, visible: dict | None = None) -> str:
    """Describe what this assistant covers: specialist topics, documents, examples."""
    specialists = [a for a in agents.values() if a.id != GENERAL]
    docs = list((documents_metadata if visible is None else visible).values())
    parts = []
    if specialists:
        lines = []
        for a in specialists:
            name = a.name or a.id
            lines.append(f"• {name}: {a.description}" if a.description else f"• {name}")
        parts.append("I can answer questions about these topics:\n" + "\n".join(lines))
    else:
        parts.append("I answer questions from the documents you upload.")
    if docs:
        shown = docs[:10]
        lines = [f"• {d.get('filename', '?')}" for d in shown]
        if len(docs) > len(shown):
            lines.append(f"• …and {len(docs) - len(shown)} more")
        parts.append(f"I currently search {len(docs)} document(s):\n" + "\n".join(lines))
    else:
        parts.append("No documents are uploaded yet — upload a file and ask away.")
    parts.append(
        "Try a specific question, for example:\n"
        "• \"What are the side effects of X?\"\n"
        "• \"Summarise the main findings in the documents.\""
    )
    return "\n\n".join(parts)

# ---------- import upload router ----------
try:
    from backend.routes.upload import router as upload_router
except Exception as e:
    print(f"WARNING: upload router failed to import: {e}")
    upload_router = None

# ---------- request/response models ----------
class ChatRequest(BaseModel):
    query: str
    k: int = 3
    session_id: str | None = None  # continue a conversation; a new session is created when empty
    thread_id: str = "default"     # older name for session_id, still accepted
    agent: str | None = None       # force a specialist agent; empty = let the router pick
    use_cache: bool = True         # False: skip the semantic cache (e.g. evaluation runs)
    workspace_id: str | None = None  # workspace to ask in; default = the user's first workspace
    regenerate: bool = False       # replace the last exchange with a fresh answer (also used for edits)

class Source(BaseModel):
    n: int | None = None           # citation number used in the answer, e.g. [1]
    doc_id: str
    file: str = ""                 # filename, or page title for a web result
    url: str = ""                  # web results only
    chunk: str
    distance: float | None = None  # vector-search distance (lower = closer)
    score: float | None = None     # cross-encoder relevance (higher = better)
    section: str = ""              # heading of the section the chunk is in
    page_start: int | None = None  # PDF pages the chunk spans (1-based)
    page_end: int | None = None

class ChatResponse(BaseModel):
    answer: str
    mode: str = "general"          # "rag", "web" (live search), "library" (document list), "overview" (capabilities), or "general"
    sources: list[Source] = []     # the chunks the model was given, numbered as cited
    cached: bool = False           # answer replayed from the semantic cache
    agent: str = GENERAL           # the specialist agent that answered
    rewritten_query: str | None = None  # standalone form of a follow-up question
    session_id: str | None = None
    trace_id: str | None = None    # open it on the admin page to see every step
    stopped: bool = False          # the client stopped the stream; the answer is partial

class SessionRename(BaseModel):
    title: str

class SearchRequest(BaseModel):
    query: str
    k: int = 5
    agent: str | None = None       # search only this agent's documents
    workspace_id: str | None = None

class SearchHit(BaseModel):
    doc_id: str
    file: str = ""
    chunk: str
    distance: float | None = None
    score: float | None = None
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None

class FeedbackRequest(BaseModel):
    trace_id: str
    rating: int                    # 1 = thumbs up, -1 = thumbs down
    comment: str = ""

# ---------- retrieval ----------
def location(meta: dict) -> dict:
    """Section and pages of a chunk, from its Chroma metadata."""
    return {"section": str(meta.get("section") or ""),
            "page_start": meta.get("page_start"), "page_end": meta.get("page_end")}


def pages_label(meta: dict) -> str:
    ps, pe = meta.get("page_start"), meta.get("page_end")
    if ps is None:
        return ""
    return f"p. {ps}" if pe in (None, ps) else f"pp. {ps}-{pe}"


def citation_label(meta: dict) -> str:
    """How an excerpt is introduced to the LLM, e.g. 'crestor.pdf, p. 3 - 2.2 Dosage'."""
    parts = [str(meta.get("file") or "an uploaded document")]
    if pages_label(meta):
        parts.append(pages_label(meta))
    label = ", ".join(parts)
    return f"{label} - {meta['section']}" if meta.get("section") else label


def _brief(h: dict) -> dict:
    """A hit as shown in a trace: where it is from and how it scored."""
    m = h["meta"]
    out = {"file": m.get("file"), "page": pages_label(m) or None, "section": m.get("section") or None,
           "preview": h["chunk"][:160]}
    for key in ("distance", "bm25", "score"):
        if h.get(key) is not None:
            out[key] = round(float(h[key]), 4)
    return out


def retrieve(query: str, k: int, emb: list[list[float]] | None = None,
             doc_ids: set[str] | None = None, trace: Trace | None = None) -> list[dict]:
    """Two-stage retrieval shared by /chat and /search.

    1. Candidates: the RETRIEVAL_CANDIDATES closest chunks from Chroma (seed rows
       excluded), merged by Reciprocal Rank Fusion with the top BM25 keyword
       matches (backend/hybrid.py).
    2. The cross-encoder re-orders them; the best k scoring at least
       RERANK_MIN_SCORE are returned, best first.

    doc_ids limits the search to those documents (a specialist agent's).
    Each hit: {"id", "chunk", "meta", "distance", "score"}; distance is None for
    a chunk only the keyword search found. Every stage is a span in `trace`.
    """
    trace = trace or NoTrace()
    scope = "all documents" if doc_ids is None else f"{len(doc_ids)} document(s)"
    with trace.span("retrieve", input={"query": query, "k": k, "scope": scope}) as parent:
        if doc_ids is not None and not doc_ids:
            parent.output = {"hits": [], "note": "this agent has no documents"}
            return []
        if emb is None:
            with trace.span("embed_query", input={"model": "all-MiniLM-L6-v2"}) as s:
                emb = app.state.encoder.encode([query]).tolist()
                s.output = {"dimensions": len(emb[0])}

        where = {"doc_id": {"$ne": "seed"}} if doc_ids is None else {"doc_id": {"$in": sorted(doc_ids)}}
        with trace.span("vector_search", input={"n": RETRIEVAL_CANDIDATES, "metric": "cosine"}) as s:
            res = chroma_retry(lambda: app.state.collection.query(
                query_embeddings=emb, n_results=RETRIEVAL_CANDIDATES, where=where,
                include=["documents", "metadatas", "distances"],
            ))
            vector_hits = [
                {"id": i, "chunk": c, "meta": m or {}, "distance": d}
                for i, c, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
            ] if res.get("ids") else []
            s.output = {"count": len(vector_hits), "top": [_brief(h) for h in vector_hits[:8]]}

        if not rerank_enabled():
            hits = [{**h, "score": None} for h in vector_hits
                    if h["distance"] is not None and h["distance"] <= RETRIEVAL_MAX_DISTANCE][:k]
            parent.output = {"mode": "vector only (rerank off)", "max_distance": RETRIEVAL_MAX_DISTANCE,
                             "hits": [_brief(h) for h in hits]}
            return hits

        candidates = vector_hits
        if hybrid_enabled():
            with trace.span("keyword_search", input={"algorithm": "BM25", "n": RETRIEVAL_CANDIDATES}) as s:
                keyword_hits = keyword_index.search(app.state.collection, query, RETRIEVAL_CANDIDATES, doc_ids)
                s.output = {"count": len(keyword_hits), "top": [_brief(h) for h in keyword_hits[:8]]}
            with trace.span("rrf_merge", input={"lists": 2, "k": 60}) as s:
                candidates = rrf_merge(vector_hits, keyword_hits, limit=RETRIEVAL_CANDIDATES + 10)
                vector_ids = {h["id"] for h in vector_hits}
                s.output = {"candidates": len(candidates),
                            "keyword_only": sum(h["id"] not in vector_ids for h in candidates)}

        with trace.span("rerank", input={"model": reranker.RERANK_MODEL, "candidates": len(candidates),
                                         "min_score": reranker.RERANK_MIN_SCORE, "top_k": k}) as s:
            ranked = reranker.rerank(app.state.reranker, query, [h["chunk"] for h in candidates], top_k=k)
            hits = [{**candidates[i], "score": score} for i, score in ranked]
            s.output = {"kept": [_brief(h) for h in hits]}
        parent.output = {"hits": [_brief(h) for h in hits]}
        return hits


def description_similarity(emb: list[list[float]]) -> dict[str, float]:
    """Cosine similarity between the question and each agent's description."""
    q = np.asarray(emb[0], dtype=float)
    q = q / (np.linalg.norm(q) or 1.0)
    return {a: float(np.dot(q, v)) for a, v in app.state.agent_embeddings.items()}

# ---------- lifespan: cold-start code ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🔄 Starting application lifespan...")

    # One process per data folder. Chroma's SQLite metadata and HNSW segments
    # are not safe for concurrent writers: two backends sharing chroma/ corrupt
    # the index ("Error finding id") and every search fails. The lock is held by
    # the OS, so a crash or a forced kill releases it automatically.
    lock_path = pathlib.Path(os.getenv("RAG_DB_PATH", "data/rag.db")).parent / "app.lock"
    app.state.instance_lock = InstanceLock(lock_path).acquire()

    app.state.start_time = time.time()

    # Document storage: local documents/ by default, or S3/MinIO when
    # STORAGE_BACKEND=s3. Fail fast (before loading models) if it is unreachable.
    try:
        app.state.storage = storage.get_storage()
    except storage.StorageError as exc:
        app.state.instance_lock.release()
        raise RuntimeError(f"Document storage is not available: {exc}") from exc
    print(f"Document storage: {app.state.storage.describe()}")

    # Vector store: Chroma (default, ./chroma) or PostgreSQL + pgvector when
    # VECTOR_BACKEND=pgvector. Fail fast before loading the embedding models.
    try:
        app.state.vector_backend, app.state.chroma = open_vector_store()
    except Exception as exc:
        app.state.instance_lock.release()
        raise RuntimeError(f"Vector store is not available: {exc}") from exc
    print(f"Vector store: {'pgvector (PostgreSQL)' if app.state.vector_backend == 'pgvector' else 'Chroma (chroma/)'}")

    # 1. Load SentenceTransformer
    app.state.encoder = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ SentenceTransformer loaded")
    app.state.reranker = reranker.load()
    print("✅ Cross-encoder reranker loaded")

    # Sessions, messages, traces and feedback: PostgreSQL when DATABASE_URL is
    # set, otherwise the local SQLite file (RAG_DB_PATH).
    app.state.store = Store(os.getenv("RAG_DB_PATH", "data/rag.db"))
    print(f"Metadata store: {'PostgreSQL' if app.state.store.backend == 'postgres' else 'SQLite'}")
    ghosts = app.state.store.prune_empty_sessions()
    if ghosts:
        print(f"🧹 Removed {ghosts} session(s) that never got a message")
    app.state.store.ensure_default_workspace()
    app.state.store.prune_auth_sessions()
    prune_old_data(app.state.store, "startup")
    # Document folders that belong to unfinished/failed ingest jobs are handled
    # by the background worker (or await a manual retry), not by startup reindex.
    pending_ingest_docs = {job["document_id"] for job in app.state.store.list_ingest_jobs(limit=100000)
                           if job.get("status") != "ready"}
    if app.state.store.count_users() == 0:
        print("🔐 No accounts yet — open /admin.html to create the owner account")
    # Specialist agents (agents.json) and their description embeddings for routing
    app.state.agents = load_agents()
    specialists = [a for a in app.state.agents.values() if a.id != GENERAL]
    vectors = app.state.encoder.encode([a.description for a in specialists], normalize_embeddings=True) \
        if specialists else []
    app.state.agent_embeddings = {a.id: np.asarray(v) for a, v in zip(specialists, vectors)}
    print(f"🤖 Agents: {', '.join(app.state.agents)}")
    app.state.rate_limiter = security.make_rate_limiter(app.state.store)
    if not os.getenv("ADMIN_API_KEY"):
        print("ℹ️ ADMIN_API_KEY is not set: /admin works for signed-in platform admins; "
              "document deletion stays open until accounts or a key are configured")
    
    # 2. Get or create the vector collection (Chroma or pgvector; opened above)
    try:
        app.state.collection = app.state.chroma.get_collection("docs")
        print(f"📚 Loaded existing collection with {app.state.collection.count()} documents")
    except Exception:
        app.state.collection = app.state.chroma.create_collection(
            name="docs",
            metadata={"hnsw:space": "cosine"}
        )
        print(f"📚 Created new {app.state.vector_backend} collection (cosine)")
    
    # 4. Seed only if empty
    if app.state.collection.count() == 0:
        docs = [
            "GDPR applies to any company processing EU residents data.",
            "Paracetamol typical dose is 500-1000 mg.",
            "AWS free-tier includes 750 h of t2.micro per month."
        ]
        embs = app.state.encoder.encode(docs).tolist()
        app.state.collection.add(
            documents=docs,
            embeddings=embs,
            ids=[f"seed{i}" for i in range(len(docs))],
            metadatas=[{"doc_id": "seed", "file": "seed_data"}] * len(docs)
        )
        print(f"🌱 Seeded with {len(docs)} example documents")
    
    # 5. Re-index logic: only rewrite documents whose content actually changed.
    #    New or unchanged documents must not throw away cached answers; only an
    #    edited or deleted document can make an existing answer stale.
    docstore = app.state.storage
    changed_ids = set()  # edited or deleted documents: their answers are stale
    added_count = 0      # brand-new document; its chunks are added, answers stay valid
    for doc_id in docstore.list_documents():
        if doc_id in pending_ingest_docs: continue
        try:
            files = docstore.list_files(doc_id)
            original_name = next((f"original{ext}" for ext in storage.SUPPORTED_EXTENSIONS
                                  if f"original{ext}" in files), None)
            if not original_name: continue

            file_type = pathlib.Path(original_name).suffix[1:]
            # Local backend: the file itself. S3: download into the documents/ cache.
            original_file = docstore.materialize(f"{doc_id}/{original_name}")
            meta_text = docstore.read_text(f"{doc_id}/meta.json")
            meta = json.loads(meta_text) if meta_text is not None else {
                "document_id": doc_id,
                "filename": original_name,
                "file_type": file_type,
                "original_path": str(original_file),
            }
            # Documents from older versions belong to the default workspace
            # and are visible to its members.
            meta_changed = False
            for key, default in (("workspace_id", "default"), ("visibility", "workspace"),
                                 ("uploaded_by", None)):
                if key not in meta:
                    meta[key] = default
                    meta_changed = True
            if "content_hash" not in meta:
                meta["content_hash"] = hashlib.sha256(original_file.read_bytes()).hexdigest()
                meta_changed = True
            # The stored file is "original.pdf"; chunks must carry the real name.
            filename = meta.get("filename") or original_name
            result = process_document_sync(
                str(original_file), filename, file_type,
                chunk_size=1000, chunk_overlap=200
            )
            if not result or not result["chunks"]: continue

            # Same text as last time and its chunks are still indexed?
            # Then leave the document (and the answer cache) alone.
            stored = app.state.collection.get(where={"doc_id": doc_id}, limit=1)
            same_text = meta.get("text_hash") == result["text_hash"]
            same_chunker = meta.get("chunker_version") == CHUNKER_VERSION
            if same_text and same_chunker and stored["ids"]:
                if meta_changed and meta_text is not None:
                    docstore.write_text(f"{doc_id}/meta.json", json.dumps(meta, indent=2))
                documents_metadata[doc_id] = meta
                continue

            # If we had a hash and it no longer matches, the content changed.
            # No hash and no chunks means this is simply a new document.
            content_changed = bool(meta.get("text_hash")) and not same_text

            # Content changed (or the index was lost): replace its chunks.
            if stored["ids"]:
                app.state.collection.delete(where={"doc_id": doc_id})
            ids = [f"{doc_id}_{i}" for i in range(len(result["chunks"]))]
            embs = app.state.encoder.encode(result["chunks"]).tolist()
            app.state.collection.add(
                documents=result["chunks"],
                embeddings=embs,
                ids=ids,
                metadatas=[{"doc_id": doc_id, "file": filename, **cm, "chunk_idx": i}
                           for i, cm in enumerate(result["chunk_metas"])]
            )
            meta["text_hash"] = result["text_hash"]
            meta["chunker_version"] = CHUNKER_VERSION
            meta["total_chunks"] = len(result["chunks"])
            meta["title"] = result["title"]
            meta["preview"] = result["preview"]
            meta["section"] = result["section"]
            meta["page_count"] = result["page_count"]
            meta["workspace_id"] = meta.get("workspace_id") or "default"
            meta["visibility"] = meta.get("visibility") or "workspace"
            meta["uploaded_by"] = meta.get("uploaded_by")
            meta["content_hash"] = meta.get("content_hash") or hashlib.sha256(
                original_file.read_bytes()).hexdigest()
            docstore.write_text(f"{doc_id}/meta.json", json.dumps(meta, indent=2))
            documents_metadata[doc_id] = meta
            if content_changed:
                changed_ids.add(doc_id)
            else:
                added_count += 1
        except Exception as e:
            print(f"⚠️ Failed to re-index {doc_id}: {e}")

    # Documents deleted outside the app (or from the bucket): drop their leftover chunks.
    try:
        stored_docs = app.state.collection.get(
            where={"doc_id": {"$ne": "seed"}}, include=["metadatas"]
        )
        indexed_ids = {
            m.get("doc_id") for m in stored_docs["metadatas"] if m and m.get("doc_id")
        }
    except Exception:
        indexed_ids = set()
    on_disk = set(docstore.list_documents())
    for orphan in indexed_ids - on_disk:
        try:
            app.state.collection.delete(where={"doc_id": orphan})
            changed_ids.add(orphan)
            print(f"🗑️ Removed chunks for deleted document {orphan}")
        except Exception as e:
            print(f"⚠️ Failed to remove chunks for {orphan}: {e}")

    if changed_ids:
        print(f"🔄 {len(changed_ids)} document change(s) detected: forgetting their answers")
    elif added_count:
        print(f"➕ {added_count} new document(s) indexed: keeping cached answers")
    else:
        print("✅ Documents unchanged")

    # 6. Answer cache: only discard answers that used an edited/deleted document.
    app.state.cache = semantic_cache.open_cache(app.state.chroma)
    # Refusals cached by older versions ("I don't know based on the provided
    # documents") must never be replayed: the current prompt answers those
    # questions instead of refusing.
    semantic_cache.forget_stale(app.state.cache, is_fallback_answer)
    # Cache entries saved before workspaces existed have no workspace_id: they
    # must not be replayed for any workspace.
    semantic_cache.forget_unscoped(app.state.cache)
    if changed_ids:
        semantic_cache.forget_documents(app.state.cache, changed_ids)
    else:
        print(f"♻️ Keeping answer cache ({app.state.cache.count()} cached answers)")

    # Background ingestion: pick up queued jobs (and jobs interrupted by a restart).
    app.state.ingest = IngestionWorker(app)
    app.state.ingest.start()
    # Connector scheduler: sync due URL connectors (manual syncs are queued here).
    app.state.connectors = ConnectorManager(app)
    app.state.connectors.start()
    if not _sentry_enabled:
        init_sentry()

    print("🚀 Application startup complete")
    try:
        yield
    finally:
        app.state.connectors.stop()
        app.state.ingest.stop()
        app.state.store.close()
        # Close the vector backend. For Chroma, stop its per-path system so
        # SQLite/HNSW handles are released and the cached system is forgotten
        # (repeated app starts in one process then stay below OS handle limits).
        try:
            chroma = app.state.chroma
            if getattr(app.state, "vector_backend", "chroma") == "pgvector":
                chroma.close()
            else:
                identifier = getattr(chroma, "_identifier", None)
                chroma._system.stop()
                if identifier is not None:
                    from chromadb.api.shared_system_client import SharedSystemClient
                    SharedSystemClient._identifier_to_system.pop(identifier, None)
        except Exception:
            pass
        app.state.instance_lock.release()

# ---------- create FastAPI instance ----------
app = FastAPI(title="ProductionRAG-MCP", version="0.1.0", lifespan=lifespan)

# ---------- MIDDLEWARE: Logging & CORS ----------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    # Reject oversized uploads before reading them (the route checks the real size too).
    length = request.headers.get("content-length")
    if request.url.path.startswith("/upload") and length and length.isdigit()             and int(length) > security.max_upload_bytes() + 1024 * 1024:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": f"File too large: at most {os.getenv('MAX_UPLOAD_MB', '50')} MB"},
                            status_code=413)
    response = await call_next(request)
    for header, value in security.SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)
    if request.url.path.startswith(security.NO_STORE_PREFIXES):
        response.headers["Cache-Control"] = "no-store"
    process_time = time.perf_counter() - start_time
    if request.url.path != "/metrics":
        path_label = metrics.route_label(request.url.path)
        metrics.HTTP_REQUESTS.labels(request.method, path_label, str(response.status_code)).inc()
        metrics.HTTP_LATENCY.labels(request.method, path_label).observe(process_time)
    print(f"DEBUG: {request.method} {request.url.path} | Status: {response.status_code} | Time: {process_time:.4f}s")
    response.headers["X-Process-Time"] = str(process_time)
    return response

# Only these origins may call the API from a browser (CORS_ORIGINS to change).
# The web UI is served from the same origin through nginx, so it needs none.
app.add_middleware(
    CORSMiddleware,
    allow_origins=security.cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "X-Admin-Key"],
)

# ---------- include routers ----------
if upload_router:
    app.include_router(upload_router, prefix="/upload", tags=["upload"])
    print("✅ Upload router included at /upload")

from backend.routes.admin import router as admin_router  # noqa: E402
app.include_router(admin_router)

from backend.routes.auth import router as auth_router  # noqa: E402
app.include_router(auth_router)

# ---------- ENDPOINTS ----------

@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(security.limit_chat)])
def chat(req: ChatRequest, request: Request):
    """Answer a question. Every step is recorded as a trace (see /admin).

    A plain def on purpose: FastAPI runs it in a worker thread, so a slow LLM
    call does not freeze the server for everyone else (an async def would)."""
    actor, workspace_id, role, requested_session = prepare_chat(req, request)
    return run_chat(req, actor, workspace_id, role, requested_session)


def validate_chat(req: ChatRequest) -> None:
    req.query = security.check_query(req.query)
    if req.agent and req.agent not in app.state.agents:
        raise HTTPException(status_code=400, detail=f"Unknown agent '{req.agent}'. See GET /agents.")


def prepare_chat(req: ChatRequest, request: Request):
    """Authenticate, resolve the workspace and validate session ownership.

    Runs before any answer work (and before a stream starts), so 401/403/404
    are real HTTP errors instead of a broken stream.
    """
    validate_chat(req)
    actor = auth.require_actor(request)
    store = app.state.store
    workspace_id, role = auth.resolve_workspace(store, actor, req.workspace_id)
    usage.check_quota(store, actor, workspace_id)        # daily request quota / cost budget
    legacy = req.thread_id if req.thread_id and req.thread_id != "default" else None
    requested = req.session_id or legacy
    if requested:
        existing = store.get_session_owner(requested)
        if existing:
            owned = (existing.get("user_id") == actor.get("id")
                     and existing.get("workspace_id") == workspace_id)
            legacy_default = (actor.get("is_platform_admin") and existing.get("user_id") is None
                              and existing.get("workspace_id") == workspace_id == "default")
            if not (owned or legacy_default):
                raise HTTPException(404, "Session not found")
    return actor, workspace_id, role, requested


@app.post("/chat/stream", dependencies=[Depends(security.limit_chat)])
def chat_stream(req: ChatRequest, request: Request):
    """Same as /chat, but the answer arrives as Server-Sent Events while the model writes it:

        event: token   data: "a piece of text"        (repeated)
        event: done    data: {full ChatResponse}      (sources, agent, trace_id, ...)

    Cached and library answers arrive in one `done` event without tokens."""
    actor, workspace_id, role, requested_session = prepare_chat(req, request)
    events: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    def work():
        try:
            resp = run_chat(req, actor, workspace_id, role, requested_session,
                            on_token=lambda piece: events.put(("token", piece)),
                            stop_event=stop_event)
            events.put(("done", resp.model_dump()))
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        try:
            while (item := events.get()) is not None:
                kind, data = item
                yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        finally:
            # Normal completion or client disconnect: tell the worker to stop
            # generating tokens (a partial answer is saved with a marker).
            stop_event.set()

    # X-Accel-Buffering: tell nginx to pass each event on immediately.
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def run_chat(req: ChatRequest, actor: dict, workspace_id: str, role: str,
             requested_session: str | None = None, on_token=None, stop_event=None) -> ChatResponse:
    """The traced chat pipeline; saves messages and the trace. on_token streams the answer."""
    store = app.state.store
    started = time.time()
    last_usage.clear()
    session_id = store.ensure_session(requested_session, title=req.query.strip(),
                                      user_id=actor.get("id"), workspace_id=workspace_id)
    if req.regenerate and requested_session:
        # Regenerate/edit replaces the last user+assistant exchange.
        store.delete_last_exchange(session_id)
    trace = Trace("chat", session_id, input={"query": req.query, "k": req.k, "agent": req.agent,
                                             "use_cache": req.use_cache, "workspace_id": workspace_id,
                                             "regenerate": bool(req.regenerate)})
    trace.meta = {"llm_provider": llm_provider(), "rerank": rerank_enabled(),
                  "hybrid": rerank_enabled() and hybrid_enabled(),
                  "web_search": web_search_enabled(), "workspace_id": workspace_id}
    try:
        resp = answer_question(req, session_id, trace, actor, workspace_id, role, on_token, stop_event)
        trace.finish(output={"answer": resp.answer, "mode": resp.mode, "agent": resp.agent,
                             "cached": resp.cached, "stopped": resp.stopped,
                             "sources": [s.model_dump(exclude={"chunk"}) for s in resp.sources]})
    except Exception as e:
        print(f"❌ CHAT ERROR: {e}")
        capture_exception(e)
        trace.finish(error=e)
        resp = ChatResponse(answer="💬 I encountered an error. The trace on the admin page has the details.",
                            mode="error")
    resp.session_id, resp.trace_id = session_id, trace.id

    store.add_message(session_id, "user", req.query.strip())
    store.add_message(session_id, "assistant", resp.answer, trace.id)
    store.touch_session(session_id, resp.agent)
    store.save_trace(*trace.export(), workspace_id=workspace_id, user_id=actor.get("id"))

    # Usage & cost (tokens from the provider, estimated cost) and the audit trail.
    tokens_in = int(last_usage.get("input_tokens") or 0)
    tokens_out = int(last_usage.get("output_tokens") or 0)
    model = (last_call.get("model") or "") if (tokens_in or tokens_out) else ("cached" if resp.cached else "")
    provider = (last_call.get("provider") or llm_provider()) if (tokens_in or tokens_out) else ""
    cost = usage.estimate_cost(model, tokens_in, tokens_out)
    elapsed = time.time() - started
    store.add_usage(actor.get("id"), workspace_id, "chat", model, provider,
                    tokens_in, tokens_out, cost, elapsed * 1000)
    metrics.CHAT_REQUESTS.labels(resp.mode or "unknown", resp.agent or "general",
                                 "true" if resp.cached else "false").inc()
    metrics.CHAT_LATENCY.observe(elapsed)
    if tokens_in or tokens_out:
        metrics.LLM_TOKENS.labels(model or "unknown", "input").inc(tokens_in)
        metrics.LLM_TOKENS.labels(model or "unknown", "output").inc(tokens_out)
        metrics.LLM_COST.labels(model or "unknown").inc(cost)
    audit.log(store, actor, "chat.ask", target=trace.id,
              detail={"mode": resp.mode, "cached": resp.cached, "agent": resp.agent,
                      "query": privacy.redact(req.query.strip()[:200])},
              workspace_id=workspace_id)
    return resp


def answer_question(req: ChatRequest, session_id: str, trace: Trace,
                    actor: dict, workspace_id: str, role: str, on_token=None,
                    stop_event=None) -> ChatResponse:
    store, agents = app.state.store, app.state.agents
    stopped = False

    with trace.span("load_history") as s:
        history = store.history(session_id)
        s.output = {"turns": len(history)}

    # ACL: only documents of this workspace the actor may see take part in
    # routing, retrieval, library answers and citations.
    visible = auth.visible_documents(actor, workspace_id, role, documents_metadata)

    # Questions about the collection itself: answer from the document list.
    # Not cached, so uploads and deletes show up immediately.
    if is_library_question(req.query):
        with trace.span("library_answer") as s:
            answer = library_answer(visible)
            s.output = {"documents": len(visible)}
        return ChatResponse(answer=answer, mode="library")

    # Broad capability questions ("what can you do?"): answer from the agent
    # and document lists. Not cached — the cache would replay stale topic lists.
    if is_overview_question(req.query):
        with trace.span("overview_answer") as s:
            answer = overview_answer(agents, visible)
            s.output = {"agents": list(agents), "documents": len(visible)}
        return ChatResponse(answer=answer, mode="overview")

    # Follow-ups ("and for children?") become standalone questions for retrieval.
    query = req.query.strip()
    if history:
        with trace.span("rewrite_query", input={"question": query, "history_turns": len(history)}) as s:
            query = rewrite_query(history, query)
            s.output = {"standalone": query, "changed": query != req.query.strip()}
    rewritten = query if query != req.query.strip() else None
    web_query = query
    if history and rewritten is None and needs_rewrite(query):
        # The rewrite call failed or timed out on a follow-up ("what about
        # tomorrow?"): searching that fragment alone returns junk, so anchor
        # the web query to the previous user turn.
        web_query = f"{history[-1]['user']} {query}"

    k = max(1, min(req.k, 5))
    with trace.span("embed_query", input={"model": "all-MiniLM-L6-v2"}) as s:
        emb = app.state.encoder.encode([query]).tolist()
        s.output = {"dimensions": len(emb[0])}

    # Pick the specialist agent, then search only its documents.
    with trace.span("route", input={"requested": req.agent}) as s:
        routed_hits = None
        if req.agent:
            agent_id, scores = req.agent, {"forced": True}
        else:
            routed_hits = retrieve(query, k, emb=emb, trace=trace, doc_ids=set(visible))
            agent_id, scores = route(routed_hits, description_similarity(emb), agents, documents_metadata)
        agent = agents[agent_id]
        s.output = {"agent": agent_id, "name": agent.name, "scores": scores}

    if agent_id == GENERAL and routed_hits is not None:
        hits = routed_hits                         # already searched everything visible
    else:
        doc_ids = (set(visible) if agent_id == GENERAL
                   else documents_of(agent, documents_metadata) & set(visible))
        hits = retrieve(query, k, emb=emb, doc_ids=doc_ids, trace=trace)

    # Which chunks actually go to the model, numbered for citations.
    chunks = [h["chunk"] for h in hits]
    mode = retrieval_mode(query, chunks)

    # Deterministic tools: safe arithmetic is answered without retrieval/LLM
    # (a pure math expression is never a document question); live weather
    # (Open-Meteo) is used only when no document excerpt answers the question.
    if tools.enabled():
        calc = tools.try_calculate(query)
        if calc:
            with trace.span("tool_calculator", input={"question": query}) as s:
                s.output = calc
            metrics.TOOL_CALLS.labels("calculator").inc()
            return ChatResponse(answer=calc["answer"], mode="tool", agent=agent_id,
                                rewritten_query=rewritten)
    if mode == "general" and tools.enabled():
        if tools.is_weather_question(query):
            with trace.span("tool_weather", input={"question": query,
                                                   "location": tools.extract_location(query)}) as s:
                weather = tools.weather_answer(query)
                s.output = {"ok": bool(weather), "answer": (weather or {}).get("answer", "")[:400]}
            if weather:
                metrics.TOOL_CALLS.labels("weather").inc()
                answer = weather["answer"]
                sources = [Source(n=1, doc_id="tool", file=weather.get("source_title") or "Open-Meteo",
                                  url=weather.get("url") or "", chunk=answer[:300])]
                return ChatResponse(answer=answer, mode="tool", sources=sources, agent=agent_id,
                                    rewritten_query=rewritten)

    # No relevant document excerpt: look the question up on the web and feed the
    # snippets to the LLM as numbered context. Provider-agnostic — the same
    # context goes to Gemini, the local model, or any future provider. The
    # mode becomes "web", so a cached "general" answer from before is not
    # replayed and the web answer itself is never cached (results go stale).
    web_results = []
    if mode == "general" and web_search_enabled() and web_search.should_search(query):
        with trace.span("web_search", input={"query": web_query, "k": web_search.MAX_RESULTS}) as s:
            web_results = web_search.search(web_query)
            detail = getattr(web_search, "last_search", None) or {}
            s.output = {"count": len(web_results),
                        "provider": detail.get("provider"),
                        "freshness": detail.get("freshness"),
                        "errors": list(detail.get("errors") or [])[:3],
                        "results": [{"title": r["title"], "url": r["url"], "snippet": r["snippet"][:200],
                                     "fetched": bool(r.get("fetched"))}
                                    for r in web_results]}
        metrics.WEB_SEARCH.labels("results" if web_results else "empty").inc()
        if web_results:
            mode = "web"

    # Semantic cache: reuse the answer to a question with the same meaning.
    # Regenerate/edit asks for a fresh answer, so it bypasses the cache.
    use_cache = req.use_cache and not req.agent and not req.regenerate
    if use_cache:
        with trace.span("cache_lookup", input={"max_distance": semantic_cache.CACHE_MAX_DISTANCE}) as s:
            cached = semantic_cache.lookup(app.state.cache, emb, workspace_id)
            # Never replay a cached refusal: the current prompt answers those
            # questions, and a stale "I don't know" must not shadow that.
            # Also never replay across modes: a "general knowledge" answer
            # cached before a covering document was uploaded must not hide the
            # grounded answer retrieval can now produce (and vice versa), and
            # a web answer must not be replaced by an older non-web one.
            replay = (cached is not None and cached["mode"] == mode
                      and not is_fallback_answer(cached["answer"]))
            s.output = {"hit": cached is not None, "replayed": replay, "mode": mode}
            metrics.CACHE_EVENTS.labels("replay" if replay else ("hit_skipped" if cached is not None else "miss")).inc()
        if replay:
            return ChatResponse(answer=cached["answer"], mode=cached["mode"], cached=True, agent=agent_id,
                                sources=[Source(**src) for src in cached["sources"]],
                                rewritten_query=rewritten)

    if mode == "web":
        prompt_chunks = [r["snippet"] or r["title"] for r in web_results]
        labels = [f"{r['title']} — {r['url']}" for r in web_results]
        sources = [
            Source(n=i, doc_id="web", file=r["title"], url=r["url"], chunk=r["snippet"][:300])
            for i, r in enumerate(web_results, 1)
        ]
    else:
        sent = select_chunks(chunks) if mode == "rag" else []
        by_text = {h["chunk"].strip(): h for h in hits}
        sent_hits = [by_text[c] for c in sent if c in by_text]
        labels = [citation_label(h["meta"]) for h in sent_hits]
        prompt_chunks = [h["chunk"] for h in sent_hits]
        sources = [
            Source(n=i, doc_id=str(h["meta"].get("doc_id", "")), file=str(h["meta"].get("file", "")),
                   chunk=h["chunk"][:300],
                   distance=round(float(h["distance"]), 4) if h["distance"] is not None else None,
                   score=None if h["score"] is None else round(h["score"], 3), **location(h["meta"]))
            for i, h in enumerate(sent_hits, 1)
        ]

    with trace.span("build_prompt", input={"mode": mode, "excerpts": len(prompt_chunks), "agent": agent_id}) as s:
        system_prompt, _ = build_prompt(query, prompt_chunks, labels=labels,
                                        instructions=agent.instructions, web=(mode == "web"))
        s.output = {"system_prompt": system_prompt, "history_turns": len(history)}

    with trace.span("llm", input={"provider": llm_provider(), "question": query}) as s:
        llm_args = dict(labels=labels, history=history, instructions=agent.instructions, web=(mode == "web"))
        if on_token is None:
            answer = ask_llm(query, prompt_chunks, **llm_args)
        else:
            pieces = []
            for piece in stream_llm(query, prompt_chunks, **llm_args):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                pieces.append(piece)
                on_token(piece)
            answer = "".join(pieces)
            if stopped:
                answer = (answer.rstrip() + "\n\n_(generation stopped)_").strip()
        s.output = {"answer": answer, "model": last_call.get("model"), "provider": last_call.get("provider"),
                    "streamed": on_token is not None}
        if stopped:
            s.output["stopped"] = True
        failed = is_llm_error(answer)
        if failed:
            # Raising hands the request to run_chat's error path, which returns
            # a friendly mode="error" answer and saves the trace. The provider's
            # raw error string (e.g. "❌ API error 503: …") must never be
            # returned as a normal answer: it would be cached and scored as one.
            raise LLMError(str(answer)[:300])

    # Never cache fallback answers: a wrong "I don't know" would be replayed
    # for similar questions even after the retrieval improves. Grounded and
    # general answers are both cacheable: replay is mode-checked above, so a
    # general answer stops being replayed as soon as documents cover the topic.
    # Web answers are not cached: search results (weather, prices, news) go stale.
    if use_cache and mode != "web" and not failed and not stopped and not is_fallback_answer(answer):
        with trace.span("cache_save"):
            semantic_cache.save(app.state.cache, emb, query, answer,
                                {src.doc_id for src in sources if src.doc_id}, mode,
                                [src.model_dump() for src in sources], workspace_id=workspace_id)
            metrics.CACHE_EVENTS.labels("saved").inc()

    return ChatResponse(answer=answer, mode=mode, sources=sources, agent=agent_id,
                        rewritten_query=rewritten, stopped=stopped)

@app.post("/search", response_model=list[SearchHit], dependencies=[Depends(security.limit_chat)])
def search(req: SearchRequest, request: Request):
    """Return the chunks a question would retrieve, without calling the LLM.

    Scoped to the actor's workspace and document ACLs. Used by the MCP server
    so both interfaces share the same collection, seed filtering and reranking.
    """
    actor = auth.require_actor(request)
    req.query = security.check_query(req.query)
    if req.agent and req.agent not in app.state.agents:
        raise HTTPException(status_code=400, detail=f"Unknown agent '{req.agent}'")
    workspace_id, role = auth.resolve_workspace(app.state.store, actor, req.workspace_id)
    visible = auth.visible_documents(actor, workspace_id, role, documents_metadata)
    doc_ids = set(visible)
    if req.agent and req.agent != GENERAL:
        doc_ids &= documents_of(app.state.agents[req.agent], documents_metadata)
    k = max(1, min(req.k, RETRIEVAL_CANDIDATES))
    return [
        SearchHit(
            doc_id=str(h["meta"].get("doc_id", "")),
            file=str(h["meta"].get("file") or h["meta"].get("filename") or ""),
            chunk=h["chunk"],
            distance=round(float(h["distance"]), 4) if h["distance"] is not None else None,
            score=None if h["score"] is None else round(h["score"], 3),
            **location(h["meta"]),
        )
        for h in retrieve(req.query.strip(), k, doc_ids=doc_ids)
    ]

@app.get("/agents")
def list_agents(request: Request, workspace_id: str | None = None):
    """The specialist agents and how many documents each one searches (workspace-scoped)."""
    actor = auth.require_actor(request)
    ws_id, role = auth.resolve_workspace(app.state.store, actor, workspace_id)
    visible = auth.visible_documents(actor, ws_id, role, documents_metadata)
    return [{"id": a.id, "name": a.name, "description": a.description,
             "documents": len(documents_of(a, visible))}
            for a in app.state.agents.values()]


def _owned_session(request: Request, session_id: str):
    """The signed-in actor and a session they own (platform admins may read any)."""
    actor = auth.require_actor(request)
    session = app.state.store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.get("user_id") != actor.get("id") and not actor.get("is_platform_admin"):
        raise HTTPException(status_code=404, detail="Session not found")
    return actor, session


@app.get("/sessions")
def list_my_sessions(request: Request, workspace_id: str | None = None):
    """The signed-in user's chat history in one workspace (newest first)."""
    actor = auth.require_actor(request)
    if not actor.get("id"):
        return []
    store = app.state.store
    ws_id, _ = auth.resolve_workspace(store, actor, workspace_id)
    return store.list_sessions(limit=100, offset=0, search="", workspace_id=ws_id, user_id=actor["id"])


@app.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request):
    """A conversation's messages. Only its owner (or a platform admin) may read it."""
    _, session = _owned_session(request, session_id)
    return session


@app.patch("/sessions/{session_id}")
def rename_session(session_id: str, body: SessionRename, request: Request):
    """Rename a conversation (owner only)."""
    actor, _ = _owned_session(request, session_id)
    title = (body.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title must not be empty")
    app.state.store.rename_session(session_id, title[:80])
    return {"id": session_id, "title": title[:80]}


@app.delete("/sessions/{session_id}")
def delete_my_session(session_id: str, request: Request):
    """Delete a conversation with its messages and traces (owner only)."""
    actor, session = _owned_session(request, session_id)
    app.state.store.delete_session(session_id)
    audit.log(app.state.store, actor, "session.delete", target=session_id,
              detail={"title": session.get("title"), "self_service": True},
              workspace_id=session.get("workspace_id"))
    return {"deleted": session_id}


@app.post("/sessions/{session_id}/share")
def share_session(session_id: str, request: Request):
    """Create (or return the existing) read-only link token for a conversation."""
    actor, session = _owned_session(request, session_id)
    store = app.state.store
    existing = store.get_session_share(session_id)
    token = existing["token"] if existing else secrets.token_urlsafe(24)
    if not existing:
        store.create_session_share(token, session_id, actor.get("id"))
        audit.log(store, actor, "session.share", target=session_id,
                  workspace_id=session.get("workspace_id"))
    return {"token": token, "path": f"/shared.html?t={token}"}


@app.delete("/sessions/{session_id}/share")
def unshare_session(session_id: str, request: Request):
    """Revoke the read-only link of a conversation (owner only)."""
    actor, session = _owned_session(request, session_id)
    app.state.store.delete_session_share(session_id)
    audit.log(app.state.store, actor, "session.unshare", target=session_id,
              workspace_id=session.get("workspace_id"))
    return {"ok": True}


@app.get("/shared/{token}", dependencies=[Depends(security.limit_chat)])
def shared_session(token: str):
    """Public read-only view of a shared conversation (no ids, no trace data)."""
    session = app.state.store.get_shared_session(token)
    if not session:
        raise HTTPException(status_code=404, detail="Shared conversation not found")
    return {
        "title": session.get("title") or "(untitled)",
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
        "messages": [
            {k: m.get(k) for k in ("role", "content", "created_at", "mode", "agent", "cached",
                                   "stopped", "sources") if k in m}
            for m in session.get("messages", [])
        ],
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest, request: Request):
    """Thumbs up (1) or down (-1) on an answer, shown next to its trace."""
    security.limit_chat(request)
    actor = auth.require_actor(request)
    if req.rating not in (1, -1):
        raise HTTPException(status_code=400, detail="rating must be 1 or -1")
    trace = app.state.store.get_trace(req.trace_id)
    if not trace or (trace.get("user_id") != actor.get("id") and not actor.get("is_platform_admin")):
        raise HTTPException(status_code=404, detail="Trace not found")
    if not app.state.store.add_feedback(req.trace_id, req.rating, req.comment):
        raise HTTPException(status_code=404, detail="Trace not found")
    return {"ok": True}


@app.get("/health")
async def health_check():
    store = getattr(app.state, "store", None)
    return {
        "status": "healthy",
        "version": app.version,
        "rerank": rerank_enabled(),
        "hybrid": rerank_enabled() and hybrid_enabled(),
        "web_search": web_search_enabled(),
        "llm_provider": llm_provider(),
        "vector_backend": getattr(app.state, "vector_backend", "chroma"),
        "chroma_count": app.state.collection.count() if hasattr(app.state, 'collection') else 0,
        "ingest_queue": store.ingest_queue_counts() if store else {"queued": 0, "processing": 0},
        "uptime": time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
    }


@app.get("/metrics")
def prometheus_metrics(request: Request):
    """Prometheus text exposition. Admin-protected unless METRICS_PUBLIC=true."""
    public = os.getenv("METRICS_PUBLIC", "false").strip().lower() in ("1", "true", "yes", "on")
    if not public:
        actor = auth.require_actor(request)
        if not actor.get("is_platform_admin"):
            raise HTTPException(403, "Platform admin role required")
    return Response(metrics.render(), media_type=metrics.CONTENT_TYPE_LATEST)

@app.get("/chat/documents/info")
async def get_document_info(request: Request, workspace_id: str | None = None):
    actor = auth.require_actor(request)
    ws_id, role = auth.resolve_workspace(app.state.store, actor, workspace_id)
    visible = auth.visible_documents(actor, ws_id, role, documents_metadata)
    docs = [{"id": k, "filename": v.get("filename")} for k, v in visible.items()]
    return {"total_documents": len(docs), "documents": docs}

@app.get("/test")
async def test_endpoint():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)