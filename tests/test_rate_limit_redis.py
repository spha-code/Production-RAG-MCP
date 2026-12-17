# tests/test_rate_limit_redis.py - Redis-backed per-minute rate limits (Phase 1 · PR 7)
import fakeredis
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend import security


def make_request(ip="203.0.113.7"):
    return Request({"type": "http", "method": "POST", "path": "/chat", "headers": [],
                    "client": (ip, 12345), "query_string": b""})


def test_redis_rate_limiter_enforces_limit_per_client_and_bucket():
    limiter = security.RedisRateLimiter(client=fakeredis.FakeRedis(decode_responses=True))
    assert limiter.backend == "redis" and limiter.ping() is True
    req = make_request()
    for _ in range(3):
        limiter.check(req, "chat", 3)                       # allowed

    with pytest.raises(HTTPException) as exc:
        limiter.check(req, "chat", 3)
    assert exc.value.status_code == 429
    assert "limit is 3 per minute" in exc.value.detail
    retry = int(exc.value.headers["Retry-After"])
    assert 1 <= retry <= 61

    limiter.check(make_request("203.0.113.8"), "chat", 3)   # another client is unaffected
    limiter.check(req, "upload", 3)                         # another bucket is unaffected
    limiter.check(req, "chat", 0)                           # 0 = unlimited


def test_redis_rate_limiter_resets_in_next_minute_window(monkeypatch):
    limiter = security.RedisRateLimiter(client=fakeredis.FakeRedis(decode_responses=True))
    req = make_request()
    monkeypatch.setattr(security.time, "time", lambda: 1_700_000_000.0)   # mid-minute
    limiter.check(req, "auth", 1)
    with pytest.raises(HTTPException):
        limiter.check(req, "auth", 1)
    monkeypatch.setattr(security.time, "time", lambda: 1_700_000_120.0)   # two minutes later
    limiter.check(req, "auth", 1)


def test_make_rate_limiter_chooses_redis_or_falls_back(monkeypatch):
    store = object()
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert isinstance(security.make_rate_limiter(store), security.RateLimiter)

    class WorkingRedis:
        def __init__(self, url):
            self.url = url
            self.pinged = False

        def ping(self):
            self.pinged = True
            return True

    monkeypatch.setenv("REDIS_URL", "redis://:secret@redis.example:6379/0")
    monkeypatch.setattr(security, "RedisRateLimiter", WorkingRedis)
    limiter = security.make_rate_limiter(store)
    assert isinstance(limiter, WorkingRedis) and limiter.pinged
    assert limiter.url.startswith("redis://")

    def broken(url):
        raise ConnectionError("redis down")

    monkeypatch.setattr(security, "RedisRateLimiter", broken)
    fallback = security.make_rate_limiter(store)             # outage -> database limiter, limits stay on
    assert isinstance(fallback, security.RateLimiter) and fallback.backend == "database"


def test_redis_limiter_used_by_app_when_configured(client, monkeypatch):
    """The app's request dependency goes through RedisRateLimiter when wired up."""
    fake = security.RedisRateLimiter(client=fakeredis.FakeRedis(decode_responses=True))
    client.app.state.rate_limiter = fake
    monkeypatch.setenv("RATE_LIMIT_CHAT", "2")
    # /search is behind limit_chat and cheap (no LLM); it is rate-limited per client.
    monkeypatch.setattr(client.app.state.rate_limiter, "_redis",
                        fakeredis.FakeRedis(decode_responses=True))
    statuses = [client.post("/search", json={"query": "nothing here"}).status_code for _ in range(4)]
    assert statuses[:2] == [200, 200]
    assert statuses[2] == 429 and statuses[3] == 429
