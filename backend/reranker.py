# backend/reranker.py - re-orders retrieved chunks with a cross-encoder
"""
Vector search compares two embeddings made separately: one for the question,
one for each chunk. That is fast enough to scan every chunk, but rough.

A cross-encoder reads the question and one chunk *together* and outputs a
relevance score. Much more accurate, but too slow to run on every chunk, so
the app first takes the closest candidates from Chroma and lets the
cross-encoder pick the best of those.
"""
from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # ~90 MB, runs on CPU

# Scores are logits (0 = the model rates the chunk 50% likely to answer the
# question). Measured on the 2026 dyslipidemia guideline: the best chunk for
# real questions scored +3.4 to +9.2, for unrelated ones ("capital of Japan",
# "weather in Berlin") -10.6 to -11.1. Indirect phrasings score low even when
# the chunk is right ("Which documents mention the ibuprofen dose?" -0.15,
# "Do any files talk about ibuprofen dosing?" -2.2), so the cutoff sits in the
# middle of the gap rather than at 0. Chunks below it are not sent to the model.
RERANK_MIN_SCORE = -5.0


def load() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


def rerank(
    model: CrossEncoder,
    query: str,
    chunks: list[str],
    top_k: int,
    min_score: float = RERANK_MIN_SCORE,
) -> list[tuple[int, float]]:
    """Score each chunk against the query. Returns (index into chunks, score)
    for the best top_k chunks scoring at least min_score, best first."""
    if not chunks:
        return []
    scores = model.predict([(query, c) for c in chunks])
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    return [(i, float(s)) for i, s in ranked[:top_k] if s >= min_score]
