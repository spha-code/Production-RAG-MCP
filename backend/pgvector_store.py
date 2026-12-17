# backend/pgvector_store.py - PostgreSQL + pgvector vector store (Phase 1 · PR 9)
"""
A Chroma-compatible collection/client subset backed by PostgreSQL and the
pgvector extension, so the app (and semantic_cache.py / hybrid.py) can use it
without code changes when VECTOR_BACKEND=pgvector.

Tables: one per collection, named pgv_<collection>:
    id TEXT PRIMARY KEY
    embedding vector(<PGVECTOR_DIM>, default 384) NOT NULL
    document TEXT
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb

Each table gets an HNSW index with vector_cosine_ops (distance `<=>`, matching
Chroma's cosine distance: 0 = same, 2 = opposite) and a GIN metadata index.
Only the operations the app uses are implemented:
    count, add, upsert, query, get, delete, plus client get/create/
    get_or_create/delete_collection and close.
Supported metadata filters: equality, $eq, $ne, $in, $nin, $and, $or.
"""
import json
import re
import threading

_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def vector_literal(values) -> str:
    """pgvector text input, e.g. [0.1,-0.2,0.3]."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def _scalar(value) -> str:
    """Metadata scalars are compared through JSONB's text form."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_where(meta_col: str, where: dict | None, params: list) -> str:
    """Translate Chroma's `where` dict into parameterised SQL.

    The field name is always passed as a parameter (`metadata ->> %s`), so no
    user-controlled text reaches the SQL string. Placeholders are appended to
    `params` in order.
    """
    if not where:
        return "TRUE"
    if not isinstance(where, dict):
        raise ValueError("where must be a dict")
    clauses = []
    for key, value in where.items():
        if key == "$and":
            if not isinstance(value, list) or not value:
                raise ValueError("$and expects a non-empty list")
            parts = [build_where(meta_col, part, params) for part in value]
            clauses.append("(" + " AND ".join(parts) + ")")
            continue
        if key == "$or":
            if not isinstance(value, list) or not value:
                raise ValueError("$or expects a non-empty list")
            parts = [build_where(meta_col, part, params) for part in value]
            clauses.append("(" + " OR ".join(parts) + ")")
            continue
        if not isinstance(key, str) or key.startswith("$"):
            raise ValueError(f"unsupported where key: {key!r}")
        field = f"{meta_col}->>%s"
        ops = value if isinstance(value, dict) else {"$eq": value}
        if not ops:
            raise ValueError(f"empty condition for metadata field {key!r}")
        for op, operand in ops.items():
            if op == "$eq":
                if operand is None:
                    params.append(key)
                    clauses.append(f"{field} IS NULL")
                else:
                    params.extend([key, _scalar(operand)])
                    clauses.append(f"{field} = %s")
            elif op == "$ne":
                if operand is None:
                    params.append(key)
                    clauses.append(f"{field} IS NOT NULL")
                else:
                    params.extend([key, _scalar(operand)])
                    clauses.append(f"{field} IS DISTINCT FROM %s")
            elif op in ("$in", "$nin"):
                if not isinstance(operand, (list, tuple, set)):
                    raise ValueError(f"{op} expects a list")
                items = [_scalar(v) for v in operand]
                params.extend([key, items])
                if op == "$in":
                    clauses.append(f"{field} = ANY(%s)")
                else:
                    clauses.append(f"COALESCE({field}, '') <> ALL(%s)")
            else:
                raise ValueError(f"unsupported metadata operator: {op}")
    return " AND ".join(clauses) if clauses else "TRUE"


class PgVectorCollection:
    """The subset of chromadb's Collection API used by the application."""

    def __init__(self, client: "PgVectorClient", name: str, table: str):
        self._client = client
        self.name = name
        self._table = table
        self.dim = client.dim

    # ---------- helpers ----------
    def _check_embeddings(self, embeddings) -> None:
        for emb in embeddings:
            if len(emb) != self.dim:
                raise ValueError(f"embedding has {len(emb)} dimensions, expected {self.dim} "
                                 "(set PGVECTOR_DIM to match the embedding model)")

    def _where(self, where, params) -> str:
        return build_where("metadata", where, params)

    # ---------- write ----------
    def _upsert(self, ids, embeddings, documents, metadatas) -> None:
        ids = list(ids or [])
        embeddings = list(embeddings or [])
        if not ids or len(ids) != len(embeddings):
            raise ValueError("ids and embeddings must be non-empty and the same length")
        self._check_embeddings(embeddings)
        documents = list(documents) if documents is not None else [None] * len(ids)
        metadatas = list(metadatas) if metadatas is not None else [{}] * len(ids)
        if len(documents) != len(ids) or len(metadatas) != len(ids):
            raise ValueError("ids, embeddings, documents and metadatas must have the same length")
        rows = []
        for entry_id, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            clean_meta = {k: v for k, v in (meta or {}).items() if v is not None}
            rows.append((str(entry_id), vector_literal(emb), doc,
                         json.dumps(clean_meta, ensure_ascii=False, default=str)))
        sql = (f"INSERT INTO {self._table} (id, embedding, document, metadata) "
               "VALUES (%s, %s::vector, %s, %s::jsonb) "
               "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, "
               "document = EXCLUDED.document, metadata = EXCLUDED.metadata")
        with self._client._lock:
            with self._client._conn.cursor() as cur:
                cur.executemany(sql, rows)

    def add(self, ids, embeddings=None, metadatas=None, documents=None, **kwargs):
        self._upsert(ids, embeddings, documents, metadatas)

    def upsert(self, ids, embeddings=None, metadatas=None, documents=None, **kwargs):
        self._upsert(ids, embeddings, documents, metadatas)

    def delete(self, ids=None, where=None, **kwargs):
        params: list = []
        if ids is not None:
            ids = [str(i) for i in ids]
            if not ids:
                return
            sql_where = "id = ANY(%s)"
            params.append(ids)
            if where:
                sql_where += " AND " + self._where(where, params)
        elif where:
            sql_where = self._where(where, params)
        else:
            raise ValueError("delete needs ids or where")
        with self._client._lock:
            with self._client._conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self._table} WHERE {sql_where}", params)

    # ---------- read ----------
    def count(self) -> int:
        with self._client._lock:
            with self._client._conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {self._table}")
                return int(cur.fetchone()[0])

    def get(self, where=None, limit=None, include=None, **kwargs) -> dict:
        include = list(include) if include is not None else ["documents", "metadatas"]
        params: list = []
        where_sql = self._where(where, params)
        sql = f"SELECT id, document, metadata FROM {self._table} WHERE {where_sql} ORDER BY id"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(int(limit))
        with self._client._lock:
            with self._client._conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        out = {"ids": [row[0] for row in rows]}
        if "documents" in include:
            out["documents"] = [row[1] for row in rows]
        if "metadatas" in include:
            out["metadatas"] = [row[2] or {} for row in rows]
        return out

    def query(self, query_embeddings, n_results: int = 10, where=None, include=None, **kwargs) -> dict:
        queries = list(query_embeddings or [])
        if not queries:
            raise ValueError("query_embeddings must not be empty")
        self._check_embeddings(queries)
        n_results = int(n_results)
        out = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        for emb in queries:
            vec = vector_literal(emb)
            params: list = [vec]
            where_sql = self._where(where, params)
            sql = (f"SELECT id, document, metadata, embedding <=> %s::vector AS distance "
                   f"FROM {self._table} WHERE {where_sql} "
                   f"ORDER BY embedding <=> %s::vector LIMIT %s")
            params.extend([vec, max(1, n_results)])
            with self._client._lock:
                with self._client._conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
            out["ids"].append([row[0] for row in rows])
            out["documents"].append([row[1] for row in rows])
            out["metadatas"].append([row[2] or {} for row in rows])
            out["distances"].append([float(row[3]) for row in rows])
        return out


class PgVectorClient:
    """Minimal Chroma client counterpart backed by PostgreSQL + pgvector."""

    backend = "pgvector"

    def __init__(self, dsn: str, dim: int = 384, connect_timeout: int = 10):
        if not dsn.lower().startswith(("postgres://", "postgresql://")):
            raise RuntimeError("pgvector needs a PostgreSQL DSN (DATABASE_URL or VECTOR_DATABASE_URL)")
        self.dim = int(dim)
        if self.dim <= 0:
            raise RuntimeError("PGVECTOR_DIM must be a positive integer")
        try:
            import psycopg
        except ImportError as exc:          # pragma: no cover - declared dependency
            raise RuntimeError("psycopg is not installed (needed for VECTOR_BACKEND=pgvector)") from exc
        self._lock = threading.RLock()
        try:
            self._conn = psycopg.connect(dsn, autocommit=True, connect_timeout=connect_timeout)
        except Exception as exc:
            raise RuntimeError(f"cannot connect to PostgreSQL for pgvector: {type(exc).__name__}") from exc
        try:
            with self._conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except Exception as exc:
            self._conn.close()
            raise RuntimeError("pgvector extension is not available in this PostgreSQL database "
                                f"({type(exc).__name__})") from exc

    def _table(self, name: str) -> str:
        if not name or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", name):
            raise ValueError(f"invalid collection name: {name!r}")
        safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
        return f"pgv_{safe}"[:63]

    def _exists(self, table: str) -> bool:
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute("SELECT to_regclass(%s)", (table,))
                return cur.fetchone()[0] is not None

    def _create(self, name: str) -> str:
        table = self._table(name)
        if not _SAFE_IDENT.match(table):
            raise ValueError(f"invalid collection name: {name!r}")
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} ("
                    "id TEXT PRIMARY KEY, "
                    f"embedding vector({self.dim}) NOT NULL, "
                    "document TEXT, "
                    "metadata JSONB NOT NULL DEFAULT '{}'::jsonb)"
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{table}_embedding "
                    f"ON {table} USING hnsw (embedding vector_cosine_ops)"
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{table}_metadata "
                    f"ON {table} USING gin (metadata)"
                )
        return table

    def get_collection(self, name: str):
        table = self._table(name)
        if not self._exists(table):
            raise ValueError(f"Collection {name} does not exist")
        return PgVectorCollection(self, name, table)

    def create_collection(self, name: str, metadata=None):
        table = self._table(name)
        if self._exists(table):
            raise ValueError(f"Collection {name} already exists")
        self._create(name)
        return PgVectorCollection(self, name, table)

    def get_or_create_collection(self, name: str, metadata=None):
        table = self._create(name)
        return PgVectorCollection(self, name, table)

    def delete_collection(self, name: str):
        table = self._table(name)
        with self._lock:
            with self._conn.cursor() as cur:
                cur.execute(f"DROP TABLE IF EXISTS {table}")

    def close(self):
        with self._lock:
            self._conn.close()
