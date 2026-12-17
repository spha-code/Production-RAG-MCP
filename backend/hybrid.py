# backend/hybrid.py - keyword search (BM25) and Reciprocal Rank Fusion
"""
Embeddings match meaning but blur exact tokens: "rosuvastatin 5 mg" and
"atorvastatin 10 mg" look alike to them. BM25 scores chunks by the exact
words they share with the query, weighting rare words (drug names, codes)
higher. The two result lists are merged with Reciprocal Rank Fusion:

    rrf(chunk) = sum over lists of 1 / (RRF_K + rank in that list)

RRF needs only ranks, not scores, so the two scales never have to be
compared. The cross-encoder then reranks the merged candidates.
"""
import re
import time

from rank_bm25 import BM25Okapi

RRF_K = 60   # the usual constant from the RRF paper; dampens the top ranks

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_STOP = set("a an and are as at be by can do does for from how i in is it of on or "
            "should that the this to was what when which who why with you".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class KeywordIndex:
    """BM25 over every document chunk in the Chroma collection. Built lazily and
    rebuilt whenever the collection changed (see invalidate())."""

    def __init__(self):
        self._key = None
        self._bm25 = None
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._generation = 0

    def invalidate(self) -> None:
        """Call after chunks were added or deleted."""
        self._generation += 1

    def _fetch(self, collection):
        """Read all chunks, retrying the transient Chroma "hnsw segment reader:
        Nothing found on disk" race right after a background write."""
        for attempt in range(4):
            try:
                return collection.get(where={"doc_id": {"$ne": "seed"}},
                                      include=["documents", "metadatas"])
            except Exception as exc:
                if attempt == 3 or "hnsw segment reader" not in str(exc):
                    raise
                time.sleep(0.2 * (attempt + 1))

    def _ensure(self, collection) -> None:
        key = (self._generation, collection.count())
        if key == self._key:
            return
        data = self._fetch(collection)
        self._ids, self._docs = data["ids"], data["documents"]
        self._metas = [m or {} for m in data["metadatas"]]
        self._bm25 = BM25Okapi([tokenize(d) for d in self._docs]) if self._docs else None
        self._key = key

    def search(self, collection, query: str, n: int, doc_ids: set[str] | None = None) -> list[dict]:
        """Top n chunks by BM25, best first, only those sharing a word with the query
        (and, when doc_ids is given, only chunks of those documents)."""
        self._ensure(collection)
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        allowed = range(len(scores)) if doc_ids is None else             [i for i in range(len(scores)) if self._metas[i].get("doc_id") in doc_ids]
        best = sorted(allowed, key=lambda i: scores[i], reverse=True)[:n]
        return [{"id": self._ids[i], "chunk": self._docs[i], "meta": self._metas[i],
                 "distance": None, "bm25": float(scores[i])}
                for i in best if scores[i] > 0]


def rrf_merge(*ranked_lists: list[dict], limit: int) -> list[dict]:
    """Merge lists of hits (each with an "id"), best first, by Reciprocal Rank Fusion.
    A hit found by several lists keeps the fields of the first list it appears in."""
    scores, hits = {}, {}
    for hits_list in ranked_lists:
        for rank, h in enumerate(hits_list, 1):
            scores[h["id"]] = scores.get(h["id"], 0.0) + 1.0 / (RRF_K + rank)
            hits.setdefault(h["id"], h)
    order = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [hits[i] for i in order]


keyword_index = KeywordIndex()
