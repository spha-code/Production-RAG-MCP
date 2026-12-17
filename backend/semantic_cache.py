# backend/semantic_cache.py - reuse answers for questions that mean the same thing
#
# Past questions are stored as embeddings in their own Chroma collection,
# next to (but separate from) the "docs" collection. Before calling the LLM,
# /chat looks for a past question close enough in meaning and returns its
# saved answer instead.
import json
import uuid
from datetime import datetime, UTC

CACHE_COLLECTION = "answer_cache"

# Cosine distance: 0 = same meaning. Above this, questions count as different.
# Measured with all-MiniLM-L6-v2: rephrasings of one question scored 0.04-0.15,
# different questions ("capital of France" vs "of Germany", "dose" vs
# "side effects") scored 0.30+. 0.20 sits in the gap.
CACHE_MAX_DISTANCE = 0.20


def open_cache(chroma_client):
    return chroma_client.get_or_create_collection(
        name=CACHE_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def lookup(cache, embedding: list[list[float]], workspace_id: str = "default") -> dict | None:
    """Return the saved answer (plus its mode and sources), or None.

    Answers are scoped per workspace: a cache entry can only be replayed for
    questions asked in the workspace that produced it.
    """
    if cache.count() == 0:
        return None
    hit = cache.query(query_embeddings=embedding, n_results=1,
                      where={"workspace_id": workspace_id})
    if not hit["ids"][0]:
        return None
    distance = hit["distances"][0][0]
    if distance > CACHE_MAX_DISTANCE:
        return None
    meta = hit["metadatas"][0][0] or {}
    print(f"⚡ Cache hit (distance {distance:.3f}): {hit['documents'][0][0]!r}")
    try:
        sources = json.loads(meta.get("sources") or "[]")
    except (TypeError, ValueError):
        sources = []
    return {
        "answer": meta.get("answer", ""),
        "mode": meta.get("mode", "general"),
        "sources": sources,
    }


def save(
    cache,
    embedding: list[list[float]],
    question: str,
    answer: str,
    doc_ids=(),
    mode: str = "general",
    sources=None,
    workspace_id: str = "default",
) -> None:
    """Store a question and its answer, remembering which documents it used.

    Errors are never cached. `doc_ids` lets an edit or delete discard only the
    answers that actually relied on a document, instead of the whole cache.
    `mode` and `sources` are replayed on a cache hit so the UI can still show
    where the answer came from. `workspace_id` isolates answers between
    workspaces.
    """
    if not answer or answer.startswith("❌") or "not configured" in answer:
        return
    doc_id_list = ",".join(sorted({d for d in doc_ids if d}))
    cache.add(
        ids=[str(uuid.uuid4())],
        embeddings=embedding,
        documents=[question],
        metadatas=[{
            "answer": answer,
            "created": datetime.now(UTC).isoformat(),
            "doc_ids": doc_id_list,
            "mode": mode,
            "sources": json.dumps(sources or [], ensure_ascii=False),
            "workspace_id": workspace_id,
        }],
    )


def forget_unscoped(cache) -> int:
    """Drop cached answers saved before workspace scoping (no workspace_id):
    they cannot be attributed to a workspace, so they must never be replayed."""
    if cache.count() == 0:
        return 0
    entries = cache.get(include=["metadatas"])
    stale = [entry_id for entry_id, meta in zip(entries["ids"], entries["metadatas"])
             if not (meta or {}).get("workspace_id")]
    if stale:
        cache.delete(ids=stale)
        print(f"🧹 Forgot {len(stale)} cached answer(s) without a workspace")
    return len(stale)


def forget_documents(cache, doc_ids) -> int:
    """Delete cached answers that were built from any of `doc_ids`.

    Entries saved before source tracking existed have no "doc_ids" key. They
    can't be attributed to a document, so they are treated as affected and
    removed, which keeps stale answers out even for old cache entries.
    """
    doc_ids = {d for d in doc_ids if d}
    if not doc_ids or cache.count() == 0:
        return 0

    entries = cache.get(include=["metadatas"])
    stale = []
    for entry_id, meta in zip(entries["ids"], entries["metadatas"]):
        sources = (meta or {}).get("doc_ids")
        if sources is None or set(filter(None, sources.split(","))) & doc_ids:
            stale.append(entry_id)

    if stale:
        cache.delete(ids=stale)
        print(f"🧹 Forgot {len(stale)} cached answer(s) for {', '.join(sorted(doc_ids))}")
    return len(stale)


def forget_stale(cache, is_stale) -> int:
    """Delete cached answers for which `is_stale(answer)` is true.

    Used at startup for refusals cached before the prompt stopped producing
    them: replaying an old "I don't know" would hide the better answer that
    the current code can give.
    """
    if cache.count() == 0:
        return 0

    entries = cache.get(include=["metadatas"])
    stale = [entry_id for entry_id, meta in zip(entries["ids"], entries["metadatas"])
             if is_stale(str((meta or {}).get("answer", "")))]
    if stale:
        cache.delete(ids=stale)
        print(f"🧹 Forgot {len(stale)} stale cached answer(s)")
    return len(stale)


def clear(app) -> None:
    """Drop all cached answers, e.g. for a full reset."""
    client = app.state.chroma
    try:
        client.delete_collection(CACHE_COLLECTION)
    except Exception:
        pass
    app.state.cache = open_cache(client)
    print("🧹 Answer cache cleared")
