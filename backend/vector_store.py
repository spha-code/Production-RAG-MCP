# backend/vector_store.py - choose the vector backend (Phase 1 · PR 9)
"""
VECTOR_BACKEND=chroma (default)  Chroma persistent index in ./chroma
VECTOR_BACKEND=pgvector          PostgreSQL + pgvector tables (pgv_*)

pgvector uses VECTOR_DATABASE_URL when set, otherwise DATABASE_URL (the same
PostgreSQL database as the metadata store). The embedding dimension defaults to
384 (all-MiniLM-L6-v2) and can be changed with PGVECTOR_DIM.
"""
import os


def vector_backend_name() -> str:
    name = (os.getenv("VECTOR_BACKEND") or "chroma").strip().lower() or "chroma"
    if name in ("pgvector", "postgres", "pg"):
        return "pgvector"
    if name in ("chroma", "chromadb"):
        return "chroma"
    raise RuntimeError("VECTOR_BACKEND must be 'chroma' or 'pgvector'")


def open_vector_store():
    """Return (backend_name, client). Raises RuntimeError with a clear message
    when the selected backend is misconfigured or unreachable."""
    backend = vector_backend_name()
    if backend == "chroma":
        import chromadb
        import pathlib
        return "chroma", chromadb.PersistentClient(path=str(pathlib.Path("chroma").resolve()))

    dsn = (os.getenv("VECTOR_DATABASE_URL") or os.getenv("DATABASE_URL") or "").strip()
    if not dsn.lower().startswith(("postgres://", "postgresql://")):
        raise RuntimeError("VECTOR_BACKEND=pgvector needs DATABASE_URL (or VECTOR_DATABASE_URL) "
                           "pointing at PostgreSQL with the pgvector extension")
    try:
        dim = int(os.getenv("PGVECTOR_DIM", "384") or 384)
    except ValueError as exc:
        raise RuntimeError("PGVECTOR_DIM must be a positive integer") from exc
    from backend.pgvector_store import PgVectorClient
    return "pgvector", PgVectorClient(dsn, dim=dim)
