"""Provider-agnostic web search for questions the uploaded documents cannot answer.

The search runs in the backend before the prompt is built and the result
snippets are injected as numbered context (build_prompt(..., web=True)), so it
works the same for Gemini, the local model, or any future provider.

Providers (WEB_SEARCH_PROVIDER = auto | tavily | brave | ddgs):
- tavily, brave: keyed search APIs used first when their key is set
  (TAVILY_API_KEY / BRAVE_SEARCH_API_KEY)
- ddgs: DuckDuckGo via the `ddgs` package (no key), used as fallback and when
  no key is configured (tries the engine mix, then Bing, then Yahoo because the
  engines throttle independently)

Results are optionally enriched by fetching the top pages (WEB_FETCH_PAGES,
default on; WEB_FETCH_PAGES_MAX default 2) through the SSRF-guarded page
fetcher in backend/connectors.py, so the model gets real page text instead of
only search snippets (useful for weather, news, prices, ...).

Time-sensitive questions get a freshness filter (day/week/month/year) across
all providers. Every failure returns [] so the question is still answered from
general knowledge instead of failing.
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

MAX_RESULTS = 4
SNIPPET_CHARS = 500
PAGE_CHARS = 700
SEARCH_TIMEOUT = 10
FETCH_TIMEOUT = 6
TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"

# Details of the latest search (provider, freshness, errors) for traces/metrics.
last_search: dict = {}

# Questions that clearly need no web search: greetings and plain arithmetic.
_SKIP = (
    re.compile(
        r"^(hi+|hey+|hello+|hallo|yo|thanks|thank\s+you|ty|"
        r"good\s+(morning|afternoon|evening|day))[\s!.?]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^[\s\d+\-*/().=?^%]+$"),
)

_FRESHNESS_RULES = (
    (re.compile(r"\b(today|tonight|right now|currently|current|now|"
                r"this morning|this afternoon|this evening|today's)\b", re.I), "day"),
    (re.compile(r"\b(this week|recent|recently|latest|breaking|news)\b", re.I), "week"),
    (re.compile(r"\bthis month\b", re.I), "month"),
    (re.compile(r"\bthis year\b", re.I), "year"),
)


def _off(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("0", "false", "no", "off")


def enabled() -> bool:
    """WEB_SEARCH_ENABLED, read on every call so tests can flip it."""
    return os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")


def should_search(question: str) -> bool:
    """True unless the message is a greeting or pure arithmetic."""
    q = (question or "").strip()
    if not q:
        return False
    return not any(p.search(q) for p in _SKIP)


def freshness_for(question: str) -> str | None:
    """day/week/month/year for time-sensitive questions, else None."""
    for pattern, label in _FRESHNESS_RULES:
        if pattern.search(question or ""):
            return label
    return None


def _pages_enabled() -> bool:
    return not _off("WEB_FETCH_PAGES")


# ---------- keyed providers ----------
def _search_tavily(query: str, k: int, freshness: str | None) -> list[dict]:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    payload = {"query": query, "max_results": max(k, 1), "search_depth": "basic",
               "topic": "general", "include_answer": False, "include_raw_content": False}
    if freshness in ("day", "week", "month", "year"):
        payload["time_range"] = freshness
    response = requests.post(TAVILY_URL, json=payload, timeout=SEARCH_TIMEOUT,
                             headers={"Authorization": f"Bearer {key}",
                                      "Content-Type": "application/json"})
    response.raise_for_status()
    out = []
    for item in response.json().get("results") or []:
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").strip()
        if not url.startswith(("http://", "https://")) or not (title or snippet):
            continue
        out.append({"title": title or url, "url": url, "snippet": snippet[:SNIPPET_CHARS]})
    return out[:k]


def _search_brave(query: str, k: int, freshness: str | None) -> list[dict]:
    key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    if not key:
        raise RuntimeError("BRAVE_SEARCH_API_KEY is not set")
    params = {"q": query, "count": max(k, 1)}
    mapping = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}
    if freshness in mapping:
        params["freshness"] = mapping[freshness]
    response = requests.get(BRAVE_URL, params=params, timeout=SEARCH_TIMEOUT,
                            headers={"Accept": "application/json", "X-Subscription-Token": key})
    response.raise_for_status()
    out = []
    for item in (response.json().get("web") or {}).get("results") or []:
        title = re.sub(r"<[^>]+>", "", str(item.get("title") or "")).strip()
        url = str(item.get("url") or "").strip()
        snippet = re.sub(r"<[^>]+>", "", str(item.get("description") or "")).strip()
        if not url.startswith(("http://", "https://")) or not (title or snippet):
            continue
        out.append({"title": title or url, "url": url, "snippet": snippet[:SNIPPET_CHARS]})
    return out[:k]


# ---------- ddgs (no key) ----------
def _search_once(query: str, k: int, backend: str | None, timelimit: str | None = None) -> list[dict]:
    from ddgs import DDGS

    kwargs = {"max_results": min(max(k * 2, k), 8), "timeout": SEARCH_TIMEOUT}
    if backend:
        kwargs["backend"] = backend
    if timelimit:
        kwargs["timelimit"] = timelimit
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


def _search_ddgs(query: str, k: int, freshness: str | None) -> list[dict]:
    timelimit = {"day": "d", "week": "w", "month": "m", "year": "y"}.get(freshness)
    last_error = None
    for backend in (None, "bing", "yahoo"):
        try:
            out = _search_once(query, k, backend, timelimit)
        except Exception as exc:              # offline, rate limit, parse error, ...
            last_error = exc
            continue
        if out:
            return out
    if last_error is not None:
        raise last_error
    return []


# ---------- page enrichment ----------
def _page_excerpt(url: str, chars: int = PAGE_CHARS) -> str:
    """Readable text of a result page, via the SSRF-guarded fetcher; '' on error."""
    try:
        from backend import connectors
        page = connectors.fetch_page(url, timeout=FETCH_TIMEOUT)
        parsed = connectors.parse_html(page.get("html") or "", page.get("url") or url)
        text = re.sub(r"\s+", " ", parsed.get("text") or "").strip()
        return text[:chars]
    except Exception:
        return ""


def _enrich_with_pages(results: list[dict]) -> list[dict]:
    """Replace the top results' snippets with real page text (concurrently)."""
    try:
        max_pages = max(0, int(os.getenv("WEB_FETCH_PAGES_MAX", "2") or 2))
    except ValueError:
        max_pages = 2
    targets = list(range(min(len(results), max_pages)))
    if not targets:
        return results
    with ThreadPoolExecutor(max_workers=min(2, len(targets))) as pool:
        excerpts = list(pool.map(lambda i: _page_excerpt(results[i]["url"]), targets))
    for index, excerpt in zip(targets, excerpts):
        if excerpt and len(excerpt) > 40:
            results[index]["snippet"] = excerpt[:PAGE_CHARS]
            results[index]["fetched"] = True
        elif excerpt:
            results[index]["snippet"] = excerpt
            results[index]["fetched"] = True
    return results


def search(query: str, k: int = MAX_RESULTS, freshness: str | None = None) -> list[dict]:
    """Top search results as [{"title", "url", "snippet", ...}]; [] on any error.

    Uses a keyed provider when configured (Tavily, Brave), then falls back to
    ddgs. Time-sensitive questions are filtered to recent results. With
    WEB_FETCH_PAGES enabled (default), the top pages are fetched and their text
    replaces the search snippets.
    """
    k = max(1, min(int(k), 8))
    freshness = freshness if freshness is not None else freshness_for(query)
    last_search.clear()
    last_search.update(query=query, provider=None, freshness=freshness, errors=[])

    preference = os.getenv("WEB_SEARCH_PROVIDER", "auto").strip().lower()
    if preference in ("tavily", "brave", "ddgs"):
        order = [preference]
    else:
        order = []
        if os.getenv("TAVILY_API_KEY", "").strip():
            order.append("tavily")
        if os.getenv("BRAVE_SEARCH_API_KEY", "").strip():
            order.append("brave")
        order.append("ddgs")
    if "ddgs" not in order:
        order.append("ddgs")                  # always keep the keyless fallback

    results: list[dict] = []
    for provider in order:
        try:
            if provider == "tavily":
                out = _search_tavily(query, k, freshness)
            elif provider == "brave":
                out = _search_brave(query, k, freshness)
            else:
                out = _search_ddgs(query, k, freshness)
        except Exception as exc:
            last_search["errors"].append(f"{provider}: {type(exc).__name__}: {str(exc)[:140]}")
            continue
        if out:
            last_search["provider"] = provider
            results = out
            break

    if not results:
        if last_search["errors"]:
            print(f"⚠️ Web search failed: {last_search['errors'][-1]}")
        return []
    if _pages_enabled():
        results = _enrich_with_pages(results)
    return results[:k]
