# tests/test_app.py
import io

import json
from fastapi.testclient import TestClient

from helpers import sign_in

from backend import reranker
from backend.app import app
from backend.routes.upload import documents_metadata


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    # A fresh store holds only the 3 seed sentences
    assert data["chroma_count"] == 3
    assert data["uptime"] >= 0


def test_test_endpoint(client):
    response = client.get("/test")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


def test_chat_endpoint(client, mock_llm):
    payload = {"query": "What is the dose of Paracetamol?", "thread_id": "t1", "k": 3}
    response = client.post("/chat", json=payload)

    assert response.status_code == 200
    assert response.json()["answer"] == "Mocked Gemini Response"
    mock_llm.assert_called_once()


def test_chat_excludes_seed_data(client, mock_llm):
    """Seed sentences must never be sent to the LLM as context."""
    client.post("/chat", json={"query": "What is GDPR?"})
    _, chunks = mock_llm.call_args.args
    assert chunks == []


def test_chat_cache_reuses_answer_for_rephrased_question(client, mock_llm):
    first = client.post("/chat", json={"query": "What is the capital of France?"})
    second = client.post("/chat", json={"query": "What's the capital city of France?"})

    assert first.json()["answer"] == second.json()["answer"] == "Mocked Gemini Response"
    mock_llm.assert_called_once()  # the second answer came from the cache


def test_chat_cache_misses_for_different_question(client, mock_llm):
    client.post("/chat", json={"query": "What is the capital of France?"})
    client.post("/chat", json={"query": "What is the capital of Germany?"})
    assert mock_llm.call_count == 2


def test_chat_use_cache_false_skips_the_cache(client, mock_llm):
    q = {"query": "What is the capital of France?", "use_cache": False}
    client.post("/chat", json=q)
    second = client.post("/chat", json=q)
    assert second.json()["cached"] is False
    assert mock_llm.call_count == 2
    # Nothing was saved either, so a normal request still calls the model.
    client.post("/chat", json={"query": "What is the capital of France?"})
    assert mock_llm.call_count == 3


def test_chat_errors_are_not_cached(client, mock_llm):
    mock_llm.return_value = "❌ API error 503: busy"
    first = client.post("/chat", json={"query": "What is the capital of France?"})
    second = client.post("/chat", json={"query": "What is the capital of France?"})
    assert first.json()["mode"] == second.json()["mode"] == "error"
    assert mock_llm.call_count == 2


def test_chat_error_strings_become_a_friendly_error_response(client, mock_llm):
    """A provider error is a failed request, not an answer to score or cache."""
    mock_llm.return_value = "❌ API error 503: busy"
    data = client.post("/chat", json={"query": "What is the capital of France?"}).json()

    assert data["mode"] == "error"
    assert data["answer"].startswith("💬")
    assert "❌" not in data["answer"]


def test_a_cached_refusal_from_an_older_version_is_not_replayed(client, mock_llm):
    """Old caches may hold 'I don't know' answers; they must not shadow a real one."""
    from backend import semantic_cache

    question = "What is the capital of France?"
    emb = app.state.encoder.encode([question]).tolist()
    semantic_cache.save(app.state.cache, emb, question,
                        "I don’t know based on the provided documents.", mode="general")

    mock_llm.return_value = "Paris is the capital of France."
    data = client.post("/chat", json={"query": question}).json()

    assert data["cached"] is False
    assert data["answer"] == "Paris is the capital of France."
    mock_llm.assert_called_once()


def test_cached_general_answer_is_not_replayed_once_a_document_covers_it(client, mock_llm):
    """Mode mismatch invalidates the cache: a 'general' answer cached before the
    upload must not hide the grounded answer retrieval can now produce."""
    question = "At what temperature does water boil at sea level?"
    first = client.post("/chat", json={"query": question})
    assert first.json()["mode"] == "general"          # nothing uploaded yet

    client.post("/upload/", files={"file": ("water.txt", io.BytesIO(
        "Pure water boils at 100 degrees Celsius at sea level pressure.".encode()), "text/plain")},
        data={"chunk_size": 500, "chunk_overlap": 50})

    second = client.post("/chat", json={"query": question})
    assert second.json()["cached"] is False           # stale general answer skipped
    assert second.json()["mode"] == "rag"
    assert mock_llm.call_count == 2


def test_restart_purges_cached_refusals(tmp_path, monkeypatch, mock_llm):
    """Refusals cached before the prompt improved are deleted at startup."""
    from backend import semantic_cache

    monkeypatch.chdir(tmp_path)
    documents_metadata.clear()
    question = "What is the capital of France?"

    with TestClient(app) as first:
        emb = first.app.state.encoder.encode([question]).tolist()
        semantic_cache.save(first.app.state.cache, emb, question,
                            "I don't know based on the provided documents.", mode="general")
        assert first.app.state.cache.count() == 1

    with TestClient(app) as second:
        assert second.app.state.cache.count() == 0


def test_chat_reports_sources_when_documents_are_used(client, mock_llm):
    client.post(
        "/upload/",
        files={
            "file": (
                "ibuprofen.txt",
                io.BytesIO(b"Ibuprofen adult dose is 200-400 mg every 4 to 6 hours."),
                "text/plain",
            )
        },
        data={"chunk_size": 500, "chunk_overlap": 50},
    )
    data = client.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1}).json()

    assert data["mode"] == "rag"
    assert data["cached"] is False
    assert len(data["sources"]) == 1
    source = data["sources"][0]
    assert source["file"] == "ibuprofen.txt"
    assert "Ibuprofen" in source["chunk"]
    assert isinstance(source["distance"], float)


def test_chat_reports_general_mode_without_documents(client, mock_llm):
    data = client.post("/chat", json={"query": "What is the capital of France?"}).json()

    assert data["mode"] == "general"
    assert data["sources"] == []
    assert data["cached"] is False


def test_cache_hit_replays_mode_and_sources(client, mock_llm):
    client.post(
        "/upload/",
        files={
            "file": (
                "ibuprofen.txt",
                io.BytesIO(b"Ibuprofen adult dose is 200-400 mg every 4 to 6 hours."),
                "text/plain",
            )
        },
        data={"chunk_size": 500, "chunk_overlap": 50},
    )
    question = "What is the ibuprofen dose?"
    first = client.post("/chat", json={"query": question, "k": 1}).json()
    second = client.post("/chat", json={"query": question, "k": 1}).json()

    assert second["cached"] is True
    assert second["mode"] == first["mode"] == "rag"
    assert second["sources"] == first["sources"]
    mock_llm.assert_called_once()


def test_document_info_empty(client):
    response = client.get("/chat/documents/info")
    assert response.status_code == 200
    assert response.json() == {"total_documents": 0, "documents": []}


def test_chat_validation_error(client):
    response = client.post("/chat", json={})
    assert response.status_code == 422


def test_restart_keeps_cache_when_documents_unchanged(tmp_path, monkeypatch, mock_llm):
    """Restarting with the same documents must not throw cached answers away."""
    monkeypatch.chdir(tmp_path)
    documents_metadata.clear()

    with TestClient(app) as first:
        sign_in(first)
        first.post("/chat", json={"query": "What is the capital of France?"})
    assert mock_llm.call_count == 1

    mock_llm.reset_mock()
    with TestClient(app) as second:
        sign_in(second)
        response = second.post("/chat", json={"query": "What's France's capital city?"})

    assert response.json()["answer"] == "Mocked Gemini Response"
    mock_llm.assert_not_called()  # answered from the cache that survived the restart


def test_restart_keeps_cache_when_a_document_was_added(tmp_path, monkeypatch, mock_llm):
    """A document added while the app was off must not discard cached answers."""
    monkeypatch.chdir(tmp_path)
    documents_metadata.clear()

    with TestClient(app) as first:
        sign_in(first)
        first.post("/chat", json={"query": "What is the capital of France?"})
    assert mock_llm.call_count == 1

    doc_dir = tmp_path / "documents" / "added-offline"
    doc_dir.mkdir(parents=True)
    (doc_dir / "original.txt").write_text("Ibuprofen dose is 200-400 mg.")

    mock_llm.reset_mock()
    with TestClient(app) as second:
        sign_in(second)
        response = second.post("/chat", json={"query": "What's France's capital city?"})

    assert response.json()["answer"] == "Mocked Gemini Response"
    mock_llm.assert_not_called()  # still answered from the cache


def test_restart_forgets_only_answers_that_used_the_changed_document(tmp_path, monkeypatch, mock_llm):
    """Editing one document must leave the other documents' cached answers alone."""
    monkeypatch.chdir(tmp_path)
    documents_metadata.clear()

    with TestClient(app) as first:
        sign_in(first)

        def upload(name, text):
            return first.post(
                "/upload/",
                files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
                data={"chunk_size": 500, "chunk_overlap": 50},
            ).json()["document_id"]

        ibuprofen_id = upload(
            "ibuprofen.txt", "Ibuprofen adult dose is 200-400 mg every 4 to 6 hours."
        )
        upload("paracetamol.txt", "Paracetamol adult dose is 500-1000 mg every 4 to 6 hours.")
        first.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1})
        first.post("/chat", json={"query": "What is the paracetamol dose?", "k": 1})
    assert mock_llm.call_count == 2

    (tmp_path / "documents" / ibuprofen_id / "original.txt").write_text(
        "Ibuprofen adult dose is now 800 mg every 8 hours."
    )

    mock_llm.reset_mock()
    mock_llm.return_value = "Updated ibuprofen answer"
    with TestClient(app) as second:
        sign_in(second)
        ibuprofen = second.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1})
        paracetamol = second.post("/chat", json={"query": "What is the paracetamol dose?", "k": 1})

    assert ibuprofen.json()["answer"] == "Updated ibuprofen answer"  # stale, forgotten
    assert paracetamol.json()["answer"] == "Mocked Gemini Response"  # still cached
    assert mock_llm.call_count == 1


def _upload_ibuprofen(client):
    return client.post(
        "/upload/",
        files={
            "file": (
                "ibuprofen.txt",
                io.BytesIO(b"Ibuprofen adult dose is 200-400 mg every 4 to 6 hours."),
                "text/plain",
            )
        },
        data={"chunk_size": 500, "chunk_overlap": 50},
    )


def test_search_returns_hits_without_calling_the_llm(client, mock_llm):
    _upload_ibuprofen(client)
    data = client.post("/search", json={"query": "What is the ibuprofen dose?", "k": 1}).json()

    assert len(data) == 1
    assert data[0]["file"] == "ibuprofen.txt"
    assert data[0]["doc_id"]
    assert "Ibuprofen" in data[0]["chunk"]
    mock_llm.assert_not_called()


def test_search_excludes_seed_data(client):
    data = client.post("/search", json={"query": "What is GDPR?", "k": 3}).json()
    assert data == []


def test_document_text_endpoint_returns_extracted_text(client):
    doc_id = _upload_ibuprofen(client).json()["document_id"]
    data = client.get(f"/upload/documents/{doc_id}/text").json()
    assert "Ibuprofen" in data["text"]


def test_weak_matches_are_not_sent_to_the_model(client, mock_llm):
    """An unrelated question must not be answered from the closest-but-wrong chunk."""
    _upload_ibuprofen(client)
    data = client.post("/chat", json={"query": "What is the capital of France?"}).json()

    _, chunks = mock_llm.call_args.args
    assert chunks == []
    assert data["mode"] == "general"
    assert data["sources"] == []


def test_library_question_lists_documents_without_llm(client, mock_llm):
    _upload_ibuprofen(client)
    data = client.post(
        "/chat", json={"query": "Do you have any documents stored and accessible?"}
    ).json()

    assert data["mode"] == "library"
    assert "1 document(s) stored" in data["answer"]
    assert "ibuprofen.txt" in data["answer"]
    mock_llm.assert_not_called()


def test_library_question_with_no_documents(client, mock_llm):
    data = client.post("/chat", json={"query": "Which files do you have?"}).json()
    assert data["mode"] == "library"
    assert "No documents" in data["answer"]
    mock_llm.assert_not_called()


def test_library_answer_is_never_cached(client, mock_llm):
    """A document uploaded after the first question must show up the second time."""
    client.post("/chat", json={"query": "How many documents are there?"})
    _upload_ibuprofen(client)
    data = client.post("/chat", json={"query": "How many documents are there?"}).json()
    assert "ibuprofen.txt" in data["answer"]
    assert data["cached"] is False


def test_content_question_about_documents_still_uses_rag(client, mock_llm):
    _upload_ibuprofen(client)
    data = client.post(
        "/chat", json={"query": "Which documents mention the ibuprofen dose?", "k": 1}
    ).json()
    assert data["mode"] == "rag"
    mock_llm.assert_called_once()


def test_model_is_told_which_file_each_excerpt_came_from(client, mock_llm):
    _upload_ibuprofen(client)
    client.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1})
    assert mock_llm.call_args.kwargs["labels"][0].startswith("ibuprofen.txt")


def _upload_text(client, name: str, text: str):
    return client.post(
        "/upload/",
        files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
        data={"chunk_size": 500, "chunk_overlap": 50},
    )


def test_duplicate_upload_with_another_name_is_rejected(client):
    text = "Statins lower LDL cholesterol. Atorvastatin is taken once a day."
    first = _upload_text(client, "label.txt", text)
    docs_before = client.get("/upload/documents").json()["total_documents"]

    second = _upload_text(client, "label-copy.txt", text)

    assert second.status_code == 409
    detail = second.json()["detail"]
    assert detail["filename"] == "label.txt"
    assert detail["document_id"] == first.json()["document_id"]
    assert client.get("/upload/documents").json()["total_documents"] == docs_before


def test_reranker_puts_the_answering_chunk_first(client, mock_llm):
    """Vector search may rank a chunk that only shares words higher; the
    cross-encoder reads question and chunk together and picks the real answer."""
    _upload_text(client, "dosing.txt", "Ibuprofen is a medicine. Many people take ibuprofen for pain and fever.")
    _upload_text(client, "label.txt", "Adults should take 200 to 400 mg every 4 to 6 hours, at most 1200 mg a day.")
    data = client.post("/search", json={"query": "How many mg of ibuprofen can an adult take per day?", "k": 2}).json()

    assert data[0]["file"] == "label.txt"
    assert data[0]["score"] > 0


def test_search_results_are_ordered_by_score(client):
    _upload_ibuprofen(client)
    _upload_text(client, "paracetamol.txt", "Paracetamol adult dose is 500 mg to 1 g every 4 to 6 hours.")
    data = client.post("/search", json={"query": "What is the ibuprofen dose?", "k": 5}).json()

    scores = [hit["score"] for hit in data]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= reranker.RERANK_MIN_SCORE for s in scores)


def test_chat_sources_include_the_rerank_score(client, mock_llm):
    _upload_ibuprofen(client)
    data = client.post("/chat", json={"query": "What is the ibuprofen dose?", "k": 1}).json()
    assert isinstance(data["sources"][0]["score"], float)


def test_rerank_keeps_best_k_above_cutoff():
    class FakeModel:
        def predict(self, pairs):
            return [-2.0, 5.0, 1.0, 3.0]

    picked = reranker.rerank(FakeModel(), "q", ["a", "b", "c", "d"], top_k=3, min_score=0.0)
    assert picked == [(1, 5.0), (3, 3.0), (2, 1.0)]

    picked = reranker.rerank(FakeModel(), "q", ["a", "b", "c", "d"], top_k=3, min_score=2.0)
    assert [i for i, _ in picked] == [1, 3]
    assert reranker.rerank(FakeModel(), "q", [], top_k=3) == []


def test_rerank_can_be_switched_off(client, mock_llm, monkeypatch):
    """RERANK_ENABLED=false gives plain vector search, for A/B evaluation."""
    _upload_text(client, "label.txt", "Adults should take 200 to 400 mg of ibuprofen every 4 to 6 hours.")
    monkeypatch.setenv("RERANK_ENABLED", "false")

    assert client.get("/health").json()["rerank"] is False
    hits = client.post("/search", json={"query": "ibuprofen dose for adults", "k": 3}).json()
    assert hits and all(h["score"] is None for h in hits)
    assert client.post("/search", json={"query": "capital of Japan", "k": 3}).json() == []

    monkeypatch.setenv("RERANK_ENABLED", "true")
    assert client.get("/health").json()["rerank"] is True
    assert client.post("/search", json={"query": "ibuprofen dose for adults", "k": 3}).json()[0]["score"] is not None


def test_source_hit_counts_expected_documents_found():
    from eval.run_eval import source_hit
    assert source_hit(["a.pdf"], ["a.pdf", "b.pdf"]) == 1.0
    assert source_hit(["a.pdf", "c.pdf"], ["a.pdf", "a.pdf"]) == 0.5
    assert source_hit(["A.pdf"], ["a.pdf"]) == 1.0   # file-name check ignores case
    assert source_hit(["a.pdf"], []) == 0.0
    assert source_hit(None, ["a.pdf"]) is None


def test_eval_flags_old_refusals_but_not_marked_general_knowledge():
    from eval.run_eval import is_refusal
    assert is_refusal("I don’t know based on the provided documents.")
    assert is_refusal("Sorry, this is not in my documents.")
    assert not is_refusal("Tokyo is the capital.\n\nGeneral knowledge, not from your documents.")


def test_search_hits_carry_their_section(client, mock_llm):
    text = ("# Dosage\n" + "Adults take 10 mg of rosuvastatin once daily. " * 10 +
            "\n# Storage\n" + "Keep the tablets at room temperature, away from moisture. " * 10)
    _upload_text(client, "crestor.md", text)
    hit = client.post("/search", json={"query": "how should the tablets be stored", "k": 1}).json()[0]

    assert hit["section"] == "Storage"
    assert hit["chunk"].startswith("[crestor | Storage]")


def test_restart_reindex_keeps_the_real_filename(tmp_path, monkeypatch, mock_llm):
    """Startup re-indexing must label chunks with the uploaded name, not 'original.txt'."""
    monkeypatch.chdir(tmp_path)
    documents_metadata.clear()
    with TestClient(app) as first:
        sign_in(first)
        _upload_text(first, "label.txt", "Atorvastatin dose is 10 to 80 mg once daily.")

    # Simulate an index built by an older chunker: forces a re-index on startup.
    meta_file = next((tmp_path / "documents").glob("*/meta.json"))
    meta = json.loads(meta_file.read_text())
    meta.pop("chunker_version")
    meta_file.write_text(json.dumps(meta))

    with TestClient(app) as second:
        sign_in(second)
        hits = second.post("/search", json={"query": "atorvastatin dose", "k": 1}).json()
    assert hits[0]["file"] == "label.txt"
    assert json.loads(meta_file.read_text())["chunker_version"] >= 2


def test_hybrid_search_finds_an_exact_code_among_lookalikes(client, mock_llm):
    """A rare exact token (a batch code) among many similar chunks."""
    for i in range(25):
        _upload_text(client, f"note{i}.txt", f"Product codes are listed in the catalogue, section {i}. "
                                             "Each product code identifies one tablet strength.")
    _upload_text(client, "target.txt", "Batch QX-7731 was recalled after a labelling error on the carton.")

    hits = client.post("/search", json={"query": "product code QX-7731", "k": 5}).json()
    assert hits[0]["file"] == "target.txt"
    assert client.get("/health").json()["hybrid"] is True


def test_keyword_index_sees_new_and_deleted_documents(client, mock_llm):
    doc_id = _upload_text(client, "zeta.txt", "Zetaprofen tablets contain 50 mg of zetaprofen.").json()["document_id"]
    assert client.post("/search", json={"query": "zetaprofen", "k": 3}).json()[0]["file"] == "zeta.txt"

    client.delete(f"/upload/documents/{doc_id}")
    assert all(h["file"] != "zeta.txt" for h in client.post("/search", json={"query": "zetaprofen", "k": 3}).json())
