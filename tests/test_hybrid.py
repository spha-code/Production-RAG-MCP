# tests/test_hybrid.py - BM25 keyword search and Reciprocal Rank Fusion
from backend.hybrid import rrf_merge, tokenize


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the max dose of Rosuvastatin, 40 mg or 2.5 mg?") == \
        ["max", "dose", "rosuvastatin", "40", "mg", "2.5", "mg"]


def test_rrf_rewards_chunks_found_by_both_lists():
    vector = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    keyword = [{"id": "c"}, {"id": "d"}]
    merged = [h["id"] for h in rrf_merge(vector, keyword, limit=10)]

    assert merged[0] == "c"                       # in both lists beats rank 1 in one
    assert set(merged) == {"a", "b", "c", "d"}    # keyword-only hits are added
    assert len(rrf_merge(vector, keyword, limit=2)) == 2
