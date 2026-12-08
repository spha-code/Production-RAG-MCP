import os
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
from collections import defaultdict

# Module-style imports for Docker compatibility
from backend.gemini_llm import ask_llm, llm_provider, retrieval_mode, select_chunks
from backend import reranker, semantic_cache
from backend.chunking import CHUNKER_VERSION
from backend.hybrid import keyword_index, rrf_merge
from backend.routes.upload import process_document_sync, documents_metadata

thread_store = defaultdict(list)   # thread_id -> list[dict]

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


def rerank_enabled() -> bool:
    return _flag("RERANK_ENABLED")


# Hybrid switch: HYBRID_ENABLED=false skips the BM25 keyword list. Hybrid only
# applies with the reranker on, which provides the relevance cutoff.
def hybrid_enabled() -> bool:
    return _flag("HYBRID_ENABLED")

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


def library_answer() -> str:
    docs = list(documents_metadata.values())
    if not docs:
        return "No documents are uploaded yet. Upload a file to ask questions about it."
    lines = [f"• {d.get('filename', '?')} ({d.get('total_chunks', '?')} chunks)" for d in docs]
    return f"{len(docs)} document(s) stored:\n" + "\n".join(lines)

# ---------- import upload router ----------
print("=== DEBUG: Starting app setup ===")
try:
    from backend.routes.upload import router as upload_router
    print(f"✅ Upload router imported: {upload_router}")
except Exception as e:
    print(f"❌ Import error: {e}")
    import traceback
    traceback.print_exc()
    upload_router = None

# ---------- request/response models ----------
class ChatRequest(BaseModel):
    query: str
    k: int = 3
    thread_id: str = "default"
    use_cache: bool = True         # False: skip the semantic cache (e.g. evaluation runs)

class Source(BaseModel):
    doc_id: str
    file: str = ""
    chunk: str
    distance: float | None = None  # vector-search distance (lower = closer)
    score: float | None = None     # cross-encoder relevance (higher = better)
    section: str = ""              # heading of the section the chunk is in
    page_start: int | None = None  # PDF pages the chunk spans (1-based)
    page_end: int | None = None

class ChatResponse(BaseModel):
    answer: str
    mode: str = "general"          # "rag": chunks sent to the model; "library": answered from the document list
    sources: list[Source] = []     # the chunks the model was given, in order
    cached: bool = False           # answer replayed from the semantic cache

class SearchRequest(BaseModel):
    query: str
    k: int = 5

class SearchHit(BaseModel):
    doc_id: str
    file: str = ""
    chunk: str
    distance: float | None = None
    score: float | None = None
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None

# ---------- retrieval ----------
def location(meta: dict) -> dict:
    """Section and pages of a chunk, from its Chroma metadata."""
    return {"section": str(meta.get("section") or ""),
            "page_start": meta.get("page_start"), "page_end": meta.get("page_end")}


def retrieve(query: str, k: int, emb: list[list[float]] | None = None) -> list[dict]:
    """Two-stage retrieval shared by /chat and /search.

    1. Candidates: the RETRIEVAL_CANDIDATES closest chunks from Chroma (seed rows
       excluded), merged by Reciprocal Rank Fusion with the top BM25 keyword
       matches (backend/hybrid.py).
    2. The cross-encoder re-orders them; the best k scoring at least
       RERANK_MIN_SCORE are returned, best first.

    Each hit: {"chunk", "meta", "distance", "score"}; distance is None for a
    chunk only the keyword search found.
    """
    if emb is None:
        emb = app.state.encoder.encode([query]).tolist()
    res = app.state.collection.query(
        query_embeddings=emb,
        n_results=RETRIEVAL_CANDIDATES,
        where={"doc_id": {"$ne": "seed"}},
        include=["documents", "metadatas", "distances"],
    )
    vector_hits = [
        {"id": i, "chunk": c, "meta": m or {}, "distance": d}
        for i, c, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ] if res.get("ids") else []

    if not rerank_enabled():
        return [
            {**h, "score": None} for h in vector_hits
            if h["distance"] is not None and h["distance"] <= RETRIEVAL_MAX_DISTANCE
        ][:k]

    candidates = vector_hits
    if hybrid_enabled():
        keyword_hits = keyword_index.search(app.state.collection, query, RETRIEVAL_CANDIDATES)
        candidates = rrf_merge(vector_hits, keyword_hits, limit=RETRIEVAL_CANDIDATES + 10)

    chunks = [h["chunk"] for h in candidates]
    return [
        {**candidates[i], "score": score}
        for i, score in reranker.rerank(app.state.reranker, query, chunks, top_k=k)
    ]

# ---------- lifespan: cold-start code ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🔄 Starting application lifespan...")
    
    app.state.start_time = time.time()
    
    # 1. Load SentenceTransformer
    app.state.encoder = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ SentenceTransformer loaded")
    app.state.reranker = reranker.load()
    print("✅ Cross-encoder reranker loaded")
    
    # 2. Initialize ChromaDB
    # Absolute path: Chroma caches clients per path string, so a relative
    # "./chroma" would keep pointing at the first folder it was opened in.
    app.state.chroma = chromadb.PersistentClient(path=str(pathlib.Path("chroma").resolve()))
    
    # 3. Get or create collection
    try:
        app.state.collection = app.state.chroma.get_collection("docs")
        print(f"📚 Loaded existing collection with {app.state.collection.count()} documents")
    except Exception:
        app.state.collection = app.state.chroma.create_collection(
            name="docs",
            metadata={"hnsw:space": "cosine"}
        )
        print("📚 Created new optimized collection (hnsw:space=cosine)")
    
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
    docs_path = pathlib.Path("documents")
    changed_ids = set()  # edited or deleted documents: their answers are stale
    added_count = 0      # brand-new document; its chunks are added, answers stay valid
    if docs_path.exists():
        for doc_folder in docs_path.glob("*"):
            if not doc_folder.is_dir(): continue
            try:
                original_file = None
                for ext in (".txt", ".md", ".pdf", ".docx", ".csv"):
                    candidate = doc_folder / f"original{ext}"
                    if candidate.exists():
                        original_file = candidate
                        break
                if not original_file: continue

                file_type = original_file.suffix[1:]
                meta_file = doc_folder / "meta.json"
                meta = json.loads(meta_file.read_text()) if meta_file.exists() else {
                    "document_id": doc_folder.name,
                    "filename": original_file.name,
                    "file_type": file_type,
                    "original_path": str(original_file),
                }
                # The stored file is "original.pdf"; chunks must carry the real name.
                filename = meta.get("filename") or original_file.name
                result = process_document_sync(
                    str(original_file), filename, file_type,
                    chunk_size=1000, chunk_overlap=200
                )
                if not result or not result["chunks"]: continue

                # Same text as last time and its chunks are still indexed?
                # Then leave the document (and the answer cache) alone.
                stored = app.state.collection.get(where={"doc_id": doc_folder.name}, limit=1)
                same_text = meta.get("text_hash") == result["text_hash"]
                same_chunker = meta.get("chunker_version") == CHUNKER_VERSION
                if same_text and same_chunker and stored["ids"]:
                    documents_metadata[doc_folder.name] = meta
                    continue

                # If we had a hash and it no longer matches, the content changed.
                # No hash and no chunks means this is simply a new document.
                content_changed = bool(meta.get("text_hash")) and not same_text

                # Content changed (or the index was lost): replace its chunks.
                if stored["ids"]:
                    app.state.collection.delete(where={"doc_id": doc_folder.name})
                ids = [f"{doc_folder.name}_{i}" for i in range(len(result["chunks"]))]
                embs = app.state.encoder.encode(result["chunks"]).tolist()
                app.state.collection.add(
                    documents=result["chunks"],
                    embeddings=embs,
                    ids=ids,
                    metadatas=[{"doc_id": doc_folder.name, "file": filename, **cm, "chunk_idx": i}
                               for i, cm in enumerate(result["chunk_metas"])]
                )
                meta["text_hash"] = result["text_hash"]
                meta["chunker_version"] = CHUNKER_VERSION
                meta["total_chunks"] = len(result["chunks"])
                meta_file.write_text(json.dumps(meta, indent=2))
                documents_metadata[doc_folder.name] = meta
                if content_changed:
                    changed_ids.add(doc_folder.name)
                else:
                    added_count += 1
            except Exception as e:
                print(f"⚠️ Failed to re-index {doc_folder.name}: {e}")

        # Documents deleted outside the app: drop their leftover chunks.
        try:
            stored_docs = app.state.collection.get(
                where={"doc_id": {"$ne": "seed"}}, include=["metadatas"]
            )
            indexed_ids = {
                m.get("doc_id") for m in stored_docs["metadatas"] if m and m.get("doc_id")
            }
        except Exception:
            indexed_ids = set()
        on_disk = {p.name for p in docs_path.glob("*") if p.is_dir()}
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
    if changed_ids:
        semantic_cache.forget_documents(app.state.cache, changed_ids)
    else:
        print(f"♻️ Keeping answer cache ({app.state.cache.count()} cached answers)")

    print("🚀 Application startup complete")
    yield

# ---------- create FastAPI instance ----------
app = FastAPI(title="ProductionRAG-MCP", version="0.1.0", lifespan=lifespan)

# ---------- MIDDLEWARE: Logging & CORS ----------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    print(f"DEBUG: {request.method} {request.url.path} | Status: {response.status_code} | Time: {process_time:.4f}s")
    response.headers["X-Process-Time"] = str(process_time)
    return response

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# ---------- include routers ----------
if upload_router:
    app.include_router(upload_router, prefix="/upload", tags=["upload"])
    print("✅ Upload router included at /upload")

# ---------- ENDPOINTS ----------

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        # Questions about the collection itself: answer from the document list.
        # Not cached, so uploads and deletes show up immediately.
        if is_library_question(req.query):
            answer = library_answer()
            thread_store[req.thread_id].append({"user": req.query, "bot": answer})
            return ChatResponse(answer=answer, mode="library")

        # 1. Retrieve
        emb = app.state.encoder.encode([req.query]).tolist()

        # 0. Semantic cache: reuse the answer to a question with the same meaning
        cached = semantic_cache.lookup(app.state.cache, emb) if req.use_cache else None
        if cached is not None:
            thread_store[req.thread_id].append({"user": req.query, "bot": cached["answer"]})
            return ChatResponse(
                answer=cached["answer"],
                mode=cached["mode"],
                sources=[Source(**s) for s in cached["sources"]],
                cached=True,
            )

        # Vector search + cross-encoder rerank; weak matches are already dropped.
        hits = retrieve(req.query, min(req.k, 5), emb=emb)
        chunks = [h["chunk"] for h in hits]
        metas = [h["meta"] for h in hits]

        # Did document chunks actually reach the model? "general" means Gemini
        # answered from its own knowledge, so no embedding influenced the answer.
        mode = retrieval_mode(req.query, chunks)
        sent = set(select_chunks(chunks)) if mode == "rag" else set()

        sources: list[Source] = []
        for h in hits:
            if h["chunk"].strip() not in sent:
                continue
            sources.append(Source(
                doc_id=str(h["meta"].get("doc_id", "")),
                file=str(h["meta"].get("file", "")),
                chunk=h["chunk"][:300],
                distance=round(float(h["distance"]), 4) if h["distance"] is not None else None,
                score=None if h["score"] is None else round(h["score"], 3),
                **location(h["meta"]),
            ))

        # Which documents does this answer rest on? Stored with the cache entry
        # so editing/deleting a document only invalidates the answers that used it.
        doc_ids = {s.doc_id for s in sources if s.doc_id}

        # Level 1: server-side trace of what retrieval offered the model.
        if sources:
            detail = ", ".join(
                f"{s.file or s.doc_id} (score {s.score}, distance {s.distance})" for s in sources
            )
            print(f"🔎 Retrieval: mode=rag, {len(sources)} chunk(s) sent: {detail}")
        else:
            print(
                f"🔎 Retrieval: mode={mode}, {len(chunks)} chunk(s) retrieved, "
                f"0 sent to the model"
            )

        # 2. History & LLM
        files = [str((m or {}).get("file", "")) for m in metas]
        answer = ask_llm(req.query, chunks, files=files)
        if req.use_cache:
            semantic_cache.save(
                app.state.cache, emb, req.query, answer, doc_ids, mode,
                [s.model_dump() for s in sources],
            )

        # 3. Save History
        thread_store[req.thread_id].append({"user": req.query, "bot": answer})
        if len(thread_store[req.thread_id]) > 20:
            thread_store[req.thread_id] = thread_store[req.thread_id][-20:]
            
        return ChatResponse(answer=answer, mode=mode, sources=sources)
    except Exception as e:
        print(f"❌ CHAT ERROR: {e}")
        return ChatResponse(answer="💬 I encountered an error. Please check backend logs.")

@app.post("/search", response_model=list[SearchHit])
async def search(req: SearchRequest):
    """Return the chunks a question would retrieve, without calling the LLM.

    Used by the MCP server so both interfaces share the same collection,
    seed filtering and reranking.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")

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
        for h in retrieve(req.query.strip(), k)
    ]

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "rerank": rerank_enabled(),
        "hybrid": rerank_enabled() and hybrid_enabled(),
        "llm_provider": llm_provider(),
        "chroma_count": app.state.collection.count() if hasattr(app.state, 'collection') else 0,
        "uptime": time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
    }

@app.get("/chat/documents/info")
async def get_document_info():
    docs = [{"id": k, "filename": v.get("filename")} for k, v in documents_metadata.items()]
    return {"total_documents": len(docs), "documents": docs}

@app.get("/test")
async def test_endpoint():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)