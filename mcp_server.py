"""MCP server exposing production-rag search tools over Streamable HTTP.

This is a thin adapter over the FastAPI backend. Retrieval (embeddings,
Chroma collection, seed filtering and cross-encoder reranking) stays in the
backend so the web API and MCP clients always see the same results.
"""

import os
from urllib.parse import quote

import requests
from mcp.server.mcpserver import MCPServer

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = float(os.getenv("RAG_API_TIMEOUT", "30"))
MAX_TOP_K = 20


def _headers() -> dict:
    """Machine auth for the backend: the backend now scopes /search and document
    reads to a workspace. Send ADMIN_API_KEY (default workspace) or RAG_API_KEY."""
    key = os.getenv("RAG_API_KEY") or os.getenv("ADMIN_API_KEY")
    return {"X-Admin-Key": key} if key else {}

# --- MCP Server ---
mcp = MCPServer("production-rag-mcp")


@mcp.tool()
def search_documents(query: str, top_k: int = 5) -> str:
    """Semantic search over indexed documents.

    Args:
        query: Natural language question or keywords to search for.
        top_k: Maximum number of results to return (default 5, max 20).
    """
    if not query or not query.strip():
        return "Please provide a non-empty query."

    top_k = max(1, min(int(top_k), MAX_TOP_K))

    try:
        response = requests.post(
            f"{API_URL}/search",
            json={"query": query.strip(), "k": top_k},
            headers=_headers(),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return f"Search backend unavailable: {exc}"

    if response.status_code != 200:
        return f"Search failed ({response.status_code}): {response.text[:200]}"

    hits = response.json()
    if not hits:
        return "No relevant documents found."

    lines = []
    for hit in hits:
        score = hit.get("score")
        score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "n/a"
        filename = hit.get("file") or "unknown"
        doc_id = hit.get("doc_id", "")
        chunk = (hit.get("chunk") or "")[:300]
        lines.append(f"[relevance={score_text}] {filename} (doc_id={doc_id}): {chunk}")

    return "\n\n".join(lines)


@mcp.resource("documents://{doc_id}")
def get_document(doc_id: str) -> str:
    """Read a document's extracted text by its ID.

    Args:
        doc_id: The document ID returned by search_documents.
    """
    doc_id = quote(doc_id, safe="")

    try:
        response = requests.get(
            f"{API_URL}/upload/documents/{doc_id}/text",
            headers=_headers(),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        return f"Document backend unavailable: {exc}"

    if response.status_code == 404:
        return f"Document {doc_id} not found."
    if response.status_code != 200:
        return f"Could not read document {doc_id} ({response.status_code}): {response.text[:200]}"

    return response.json().get("text", "")


if __name__ == "__main__":
    # Streamable HTTP endpoint: http://127.0.0.1:8001/mcp
    mcp.run(
        transport="streamable-http",
        host=os.getenv("MCP_HOST", "127.0.0.1"),
        port=int(os.getenv("MCP_PORT", "8001")),
    )
