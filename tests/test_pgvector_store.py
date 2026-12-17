# tests/test_pgvector_store.py - pgvector vector-store adapter (Phase 1 · PR 9)
"""
PostgreSQL tests run when TEST_POSTGRES_URL is set (CI service is the
pgvector/pgvector:pg16 image) or when the optional `pgserver` package is
importable (it bundles the pgvector 0.6.x extension; Python 3.12).
Pure unit tests for the filter builder / backend selection always run.
"""
import os
import tempfile
from types import SimpleNamespace

import pytest


def _reset(url: str) -> None:
    import psycopg
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
        conn.execute("CREATE SCHEMA public")


@pytest.fixture(scope="module")
def pg_url():
    url = os.getenv("TEST_POSTGRES_URL")
    if url:
        yield url
        return
    try:
        import pgserver
    except ImportError:
        pytest.skip("no PostgreSQL with pgvector: set TEST_POSTGRES_URL or install pgserver (Python 3.12)")
    folder = tempfile.mkdtemp(prefix="rag_pgv_")
    server = pgserver.get_server(os.path.join(folder, "pgdata"), cleanup_mode="delete")
    try:
        yield server.get_uri()
    finally:
        server.cleanup()


# ---------- unit: filter builder, vector literal, backend selection ----------
def test_build_where_parameterises_fields_and_operators():
    from backend.pgvector_store import build_where

    params = []
    sql = build_where("metadata", {
        "workspace_id": "w1",
        "doc_id": {"$ne": "seed"},
        "$or": [{"kind": {"$in": ["a", "b"]}}, {"flag": True}, {"deleted": {"$nin": ["x"]}}],
    }, params)
    assert sql.count("metadata->>%s") == 5          # field names are never inlined
    assert "workspace_id" not in sql and "doc_id" not in sql
    assert params == ["workspace_id", "w1", "doc_id", "seed",
                      "kind", ["a", "b"], "flag", "true", "deleted", ["x"]]
    assert "IS DISTINCT FROM" in sql and "= ANY(%s)" in sql and "<> ALL(%s)" in sql

    params = []
    assert build_where("metadata", {"chunk_idx": 0, "ok": False}, params) == \
        "metadata->>%s = %s AND metadata->>%s = %s"
    assert params == ["chunk_idx", "0", "ok", "false"]
    assert build_where("metadata", None, []) == "TRUE"

    for bad in ({"x": {"$regex": "a.*"}}, {"$nor": [{"x": 1}]}, {"$and": []}, {"x": {}}):
        with pytest.raises(ValueError):
            build_where("metadata", bad, [])


def test_vector_literal_formats_floats():
    from backend.pgvector_store import vector_literal
    assert vector_literal([1, -0.5, 0.25]) == "[1.0,-0.5,0.25]"


def test_backend_selection_errors_are_clear(monkeypatch):
    from backend import vector_store

    monkeypatch.setenv("VECTOR_BACKEND", "pgvector")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("VECTOR_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="needs DATABASE_URL"):
        vector_store.open_vector_store()

    monkeypatch.setenv("VECTOR_DATABASE_URL", "sqlite:///nope.db")
    with pytest.raises(RuntimeError, match="needs DATABASE_URL"):
        vector_store.open_vector_store()

    monkeypatch.setenv("VECTOR_BACKEND", "elasticsearch")
    with pytest.raises(RuntimeError, match="chroma.*pgvector"):
        vector_store.open_vector_store()


# ---------- PostgreSQL + pgvector ----------
@pytest.fixture
def pgclient(pg_url):
    from backend.pgvector_store import PgVectorClient
    _reset(pg_url)
    client = PgVectorClient(pg_url, dim=3)
    yield client
    client.close()


def test_pgvector_collection_crud_query_distances_and_filters(pgclient):
    col = pgclient.get_or_create_collection("docs")
    assert col.count() == 0
    col.add(ids=["a", "b", "c", "d"],
            embeddings=[[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0.70710678, 0.70710678, 0]],
            documents=["alpha", "beta", "gamma", "delta"],
            metadatas=[{"doc_id": "d1", "workspace_id": "w1", "chunk_idx": 0},
                       {"doc_id": "d1", "workspace_id": "w1", "chunk_idx": 1},
                       {"doc_id": "d2", "workspace_id": "w1", "chunk_idx": 0},
                       {"doc_id": "d2", "workspace_id": "w2", "chunk_idx": 0}])
    assert col.count() == 4

    # cosine distance ordering: a (0), d (~0.293), b (1), c (2)
    res = col.query(query_embeddings=[[1, 0, 0]], n_results=3, where={"doc_id": {"$ne": "seed"}},
                    include=["documents", "metadatas", "distances"])
    assert res["ids"] == [["a", "d", "b"]]
    assert res["documents"] == [["alpha", "delta", "beta"]]
    assert res["metadatas"][0][0] == {"doc_id": "d1", "workspace_id": "w1", "chunk_idx": 0}
    distances = res["distances"][0]
    assert distances[0] == pytest.approx(0.0, abs=1e-6)
    assert distances[1] == pytest.approx(1 - 0.70710678, abs=1e-5)
    assert distances[2] == pytest.approx(1.0, abs=1e-6)

    # metadata filters: $in, equality, combined $and/$or
    assert col.query(query_embeddings=[[1, 0, 0]], n_results=5,
                     where={"doc_id": {"$in": ["d2"]}})["ids"] == [["d", "c"]]
    assert col.query(query_embeddings=[[1, 0, 0]], n_results=5,
                     where={"$and": [{"workspace_id": "w1"}, {"doc_id": "d1"}]})["ids"] == [["a", "b"]]
    assert set(col.query(query_embeddings=[[1, 0, 0]], n_results=5,
                         where={"$or": [{"workspace_id": "w2"}, {"chunk_idx": 1}]})["ids"][0]) == {"b", "d"}
    # multiple query embeddings return one result list per query
    multi = col.query(query_embeddings=[[1, 0, 0], [-1, 0, 0]], n_results=1)
    assert multi["ids"] == [["a"], ["c"]]

    # get: where / limit / include
    assert col.get(where={"doc_id": "d1"})["ids"] == ["a", "b"]
    meta_only = col.get(include=["metadatas"])
    assert set(meta_only) == {"ids", "metadatas"} and len(meta_only["ids"]) == 4
    assert len(col.get(limit=1)["ids"]) == 1
    assert col.get(where={"chunk_idx": 0})["ids"] == ["a", "c", "d"]

    # upsert replaces values and metadata; new ids can be added
    col.upsert(ids=["a", "e"], embeddings=[[0, 0, 1], [1, 0, 0]], documents=["alpha2", "epsilon"],
               metadatas=[{"doc_id": "d1", "tag": "updated"}, {"doc_id": "d3"}])
    assert col.get(where={"tag": "updated"})["ids"] == ["a"]
    assert col.get(where={"doc_id": "d3"})["ids"] == ["e"]
    assert col.count() == 5

    # delete by ids and by where
    col.delete(ids=["e"])
    assert col.get(where={"doc_id": "d3"})["ids"] == []
    col.delete(where={"doc_id": "d2"})
    assert col.count() == 2 and set(col.get()["ids"]) == {"a", "b"}

    # embedding dimension mismatch and invalid filters are rejected
    with pytest.raises(ValueError, match="dimensions"):
        col.add(ids=["x"], embeddings=[[1, 2, 3, 4]])
    with pytest.raises(ValueError, match="unsupported"):
        col.get(where={"doc_id": {"$regex": "d.*"}})

    # client collection lifecycle
    assert pgclient.get_collection("docs").count() == 2
    assert pgclient.get_or_create_collection("docs").count() == 2
    with pytest.raises(ValueError, match="already exists"):
        pgclient.create_collection("docs")
    pgclient.delete_collection("docs")
    with pytest.raises(ValueError, match="does not exist"):
        pgclient.get_collection("docs")


def test_pgvector_works_with_semantic_cache_and_keyword_index(pgclient):
    from backend import semantic_cache
    from backend.hybrid import KeywordIndex

    cache = semantic_cache.open_cache(pgclient)
    semantic_cache.save(cache, [[1, 0, 0]], "what is the dose?", "5 mg", doc_ids={"d1"},
                         mode="rag", sources=[{"file": "a.pdf"}], workspace_id="w1")
    semantic_cache.save(cache, [[0, 1, 0]], "side effects?", "nausea", doc_ids={"d2"},
                         mode="rag", workspace_id="w1")
    semantic_cache.save(cache, [[0, 0, 1]], "old refusal", "I don't know", mode="general",
                         workspace_id="w1")
    assert cache.count() == 3
    hit = semantic_cache.lookup(cache, [[0.99, 0.01, 0]], workspace_id="w1")
    assert hit == {"answer": "5 mg", "mode": "rag", "sources": [{"file": "a.pdf"}]}
    assert semantic_cache.lookup(cache, [[1, 0, 0]], workspace_id="w2") is None

    # unscoped legacy entries are removed
    cache.add(ids=["legacy"], embeddings=[[1, 0, 0]], documents=["legacy"],
              metadatas=[{"answer": "legacy"}])
    assert semantic_cache.forget_unscoped(cache) == 1
    assert semantic_cache.forget_stale(cache, lambda answer: "don't know" in answer) == 1
    assert semantic_cache.forget_documents(cache, {"d1"}) == 1
    remaining = cache.get(include=["metadatas"])
    assert len(remaining["ids"]) == 1 and remaining["metadatas"][0]["answer"] == "nausea"

    # semantic_cache.clear drops and reopens the collection
    app_stub = SimpleNamespace(state=SimpleNamespace(chroma=pgclient, cache=cache))
    semantic_cache.clear(app_stub)
    assert app_stub.state.cache.count() == 0

    # BM25 keyword index reads chunks via collection.get(where doc_id $ne seed)
    docs = pgclient.get_or_create_collection("docs")
    docs.add(ids=["1", "2", "3", "4"], embeddings=[[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.5, 0.5]],
             documents=["rosuvastatin dose is 5 mg", "atorvastatin dose is 10 mg", "seed sentence",
                        "atorvastatin side effects include muscle pain"],
             metadatas=[{"doc_id": "d1"}, {"doc_id": "d2"}, {"doc_id": "seed"}, {"doc_id": "d2"}])
    index = KeywordIndex()
    index.invalidate()
    hits = index.search(docs, "rosuvastatin dose", 2, {"d1"})
    assert hits and hits[0]["id"] == "1" and hits[0]["meta"]["doc_id"] == "d1"
    assert all(h["meta"]["doc_id"] != "seed" for h in index.search(docs, "sentence", 5))


def test_app_chat_upload_cache_and_restart_with_pgvector(pg_url, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from backend import storage
    from backend.app import app
    from backend.routes.upload import documents_metadata
    from helpers import sign_in, upload_file

    _reset(pg_url)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    documents_metadata.clear()
    storage.reset_storage()
    for key, value in {"VECTOR_BACKEND": "pgvector", "DATABASE_URL": pg_url,
                       "STORAGE_BACKEND": "local", "WEB_SEARCH_ENABLED": "false",
                       "TOOLS_ENABLED": "false"}.items():
        monkeypatch.setenv(key, value)
    try:
        with TestClient(app) as client:
            assert app.state.vector_backend == "pgvector"
            health = client.get("/health").json()
            assert health["vector_backend"] == "pgvector" and health["chroma_count"] == 3
            sign_in(client)
            resp = upload_file(client, "pgv-notes.txt",
                               b"The Orion launch code for project is MANGO-77.")
            assert resp.status_code == 200
            doc_id = resp.json()["document_id"]
            assert client.get("/health").json()["chroma_count"] == 4
            assert not (tmp_path / "chroma").exists()        # Chroma is not used at all

            hits = client.post("/search", json={"query": "Orion launch code project"}).json()
            assert hits and hits[0]["file"] == "pgv-notes.txt" and hits[0]["doc_id"] == doc_id

            with patch("backend.app.ask_llm", return_value="Mocked Gemini Response") as ask:
                first = client.post("/chat", json={"query": "What is the Orion launch code for project?"}).json()
                assert first["mode"] == "rag" and first["cached"] is False
                assert any(s["file"] == "pgv-notes.txt" for s in first["sources"])
                second = client.post("/chat", json={"query": "What is the Orion launch code for project?"}).json()
                assert second["cached"] is True and ask.call_count == 1
            spans = [s["name"] for s in client.get(f"/admin/traces/{first['trace_id']}").json()["spans"]]
            assert "vector_search" in spans and "keyword_search" in spans

        # vector rows and cached answers really live in PostgreSQL pgv_* tables
        import psycopg
        with psycopg.connect(pg_url) as conn:
            assert conn.execute("select count(*) from pgv_docs").fetchone()[0] == 4
            assert conn.execute("select count(*) from pgv_answer_cache").fetchone()[0] == 1

        # restart without any local Chroma folder or in-memory metadata: everything
        # is read back from pgvector + local documents and no duplicates are seeded
        documents_metadata.clear()
        storage.reset_storage()
        with TestClient(app) as client2:
            sign_in(client2)
            assert client2.get("/health").json()["chroma_count"] == 4
            docs = client2.get("/upload/documents").json()
            assert docs["total_documents"] == 1 and docs["documents"][0]["document_id"] == doc_id
            hits = client2.post("/search", json={"query": "Orion launch code project"}).json()
            assert hits and hits[0]["doc_id"] == doc_id
            # deleting the document removes its chunks and its cached answers
            assert client2.delete(f"/upload/documents/{doc_id}").status_code == 200
            assert client2.get("/health").json()["chroma_count"] == 3
        with psycopg.connect(pg_url) as conn:
            assert conn.execute("select count(*) from pgv_docs").fetchone()[0] == 3
            assert conn.execute("select count(*) from pgv_answer_cache").fetchone()[0] == 0
    finally:
        os.chdir(old_cwd)
        documents_metadata.clear()
        storage.reset_storage()
