"""MCP server exposing production-rag search tools over Streamable HTTP."""

import json
import pathlib

import chromadb
from sentence_transformers import SentenceTransformer
from mcp.server.mcpserver import MCPServer

# --- Setup (mirrors backend/app.py) ---
CHROMA_PATH = pathlib.Path("chroma").resolve()
COLLECTION_NAME = "docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))

try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
except Exception:
    collection = chroma_client.create_collection(COLLECTION_NAME)

encoder = SentenceTransformer(EMBED_MODEL)

RETRIEVAL_MAX_DISTANCE = 0.60

# --- MCP Server ---
mcp = MCPServer("production-rag-mcp")


@mcp.tool()
def search_documents(query: str, top_k: int = 5) -> str:
    """Semantic search over indexed documents.

    Args:
        query: Natural language question or keywords to search for.
        top_k: Maximum number of results to return (default 5).
    """
    if not query or not query.strip():
        return "Please provide a non-empty query."

    embedding = encoder.encode([query.strip()]).tolist()

    results = collection.query(
        query_embeddings=embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not docs:
        return "No matching documents found."

    lines = []
    for doc, meta, dist in zip(docs, metas, distances):
        if dist is not None and dist > RETRIEVAL_MAX_DISTANCE:
            continue
        filename = (meta or {}).get("filename", "unknown")
        lines.append(f"[distance={dist:.3f}] {filename}: {doc[:300]}")

    if not lines:
        return "No relevant documents found within the distance cutoff."

    return "\n\n".join(lines)


@mcp.resource("documents://{doc_id}")
def get_document(doc_id: str) -> str:
    """Read the full text of a document by its ID.

    Args:
        doc_id: The document ID returned by search_documents or upload.
    """
    meta_path = pathlib.Path("documents") / doc_id / "meta.json"
    if not meta_path.exists():
        return f"Document {doc_id} not found."

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    original_path = pathlib.Path(meta["original_path"])
    if not original_path.exists():
        return f"Document file not found for {doc_id}."

    return original_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    # Streamable HTTP endpoint: http://localhost:8001/mcp
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8001)
