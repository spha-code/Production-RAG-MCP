"""Provider-agnostic web search for questions the uploaded documents cannot answer.

The search runs in the backend before the prompt is built and the result
snippets are injected as numbered context (build_prompt(..., web=True)), so it
works the same for Gemini, the local OpenAI-compatible model, or any future
provider. No provider-specific function calling is involved.

DuckDuckGo is used through the `ddgs` package: no API key, no extra service.
Every failure (offline, rate limit, markup change) returns [] so a question is
still answered from general knowledge instead of failing.
"""
import os
import re

MAX_RESULTS = 4
SNIPPET_CHARS = 500
SEARCH_TIMEOUT = 10

# Questions that clearly need no web search: greetings and plain arithmetic.
_SKIP = (
    re.compile(
        r"^(hi+|hey+|hello+|hallo|yo|thanks|thank\s+you|ty|"
        r"good\s+(morning|afternoon|evening|day))[\s!.?]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^[\s\d+\-*/().=?^%]+$"),
)


def enabled() -> bool:
    """WEB_SEARCH_ENABLED, read on every call so tests can flip it."""
    return os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")


def should_search(question: str) -> bool:
    """True unless the message is a greeting or pure arithmetic."""
    q = (question or "").strip()
    if not q:
        return False
    return not any(p.search(q) for p in _SKIP)


def _search_once(query: str, k: int, backend: str | None) -> list[dict]:
    from ddgs import DDGS

    kwargs = {"max_results": min(max(k * 2, k), 8), "timeout": SEARCH_TIMEOUT}
    if backend:
        kwargs["backend"] = backend
    raw = DDGS().text(query, **kwargs) or []

    out = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "").strip()
        url = str(row.get("href") or row.get("url") or "").strip()
        snippet = str(row.get("body") or row.get("snippet") or "").strip()
        # Some engines wrap links in relative redirect paths (e.g. /go/v1/...).
        # Those cannot be cited as sources, so only absolute URLs are kept.
        if not url.startswith(("http://", "https://")) or not (title or snippet):
            continue
        out.append({"title": title or url, "url": url, "snippet": snippet[:SNIPPET_CHARS]})
    return out[:k]


def search(query: str, k: int = MAX_RESULTS) -> list[dict]:
    """Top search results as [{"title", "url", "snippet"}]; [] on any error.

    The default engine mix is tried first (usually Yahoo/Bing-backed results
    with absolute links); if that yields nothing citable — all links wrapped or
    an engine rate-limited — explicit Bing and then Yahoo retries usually
    recover (the engines throttle independently).
    """
    last_error = None
    for backend in (None, "bing", "yahoo"):
        try:
            out = _search_once(query, k, backend)
        except Exception as exc:                  # offline, rate limit, parse error, ...
            last_error = exc
            continue
        if out:
            return out
    if last_error is not None:
        print(f"⚠️ Web search failed: {type(last_error).__name__}: {str(last_error)[:120]}")
    return []
