# backend/security.py - limits, rate limiting, CORS origins, security headers
"""
Settings (environment variables, read on every request so tests can change them):

  MAX_UPLOAD_MB          largest accepted upload (default 50)
  MAX_QUERY_CHARS        longest accepted question (default 2000)
  RATE_LIMIT_CHAT        /chat and /search requests per client per minute (default 30)
  RATE_LIMIT_UPLOAD      uploads per client per minute (default 60)
  CORS_ORIGINS           comma-separated origins allowed to call the API from a browser
                         (default: localhost and 127.0.0.1 on ports 80 and 8010)
  ADMIN_API_KEY          enables /admin and is required to delete documents
"""
import hmac
import os
import time

from fastapi import HTTPException, Request

DEFAULT_ORIGINS = "http://localhost,http://127.0.0.1,http://localhost:8010,http://127.0.0.1:8010"


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def max_upload_bytes() -> int:
    return _int("MAX_UPLOAD_MB", 50) * 1024 * 1024


def max_query_chars() -> int:
    return _int("MAX_QUERY_CHARS", 2000)


def cors_origins() -> list[str]:
    return [o.strip() for o in os.getenv("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]


def client_ip(request: Request) -> str:
    # Behind nginx the real client is in X-Real-IP (the backend port is bound to
    # localhost only, so nobody else can set this header).
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "unknown")


class RateLimiter:
    """Sliding one-minute window per (client, bucket), stored in the metadata DB
    so limits survive restarts and are shared by every backend process using the
    same database. When REDIS_URL is configured, RedisRateLimiter takes over."""

    backend = "database"

    def __init__(self, store=None):
        self._store = store

    def check(self, request: Request, bucket: str, per_minute: int) -> None:
        if per_minute <= 0:
            return
        if self._store is None:
            raise RuntimeError("RateLimiter needs the Store")
        key = client_ip(request)
        now = time.time()
        self._store.prune_rate_events(now - 3600)
        count = self._store.count_rate_events(key, bucket, now - 60)
        if count >= per_minute:
            oldest = self._store.oldest_rate_event(key, bucket, now - 60)
            retry = int(60 - (now - oldest)) + 1 if oldest is not None else 60
            raise HTTPException(429, f"Too many requests: limit is {per_minute} per minute. Retry in {retry} s.",
                                headers={"Retry-After": str(max(1, retry))})
        self._store.add_rate_event(key, bucket, now)


class RedisRateLimiter:
    """One-minute fixed-window limits in Redis (INCR + PEXPIRE, atomic via a
    MULTI/EXEC pipeline), shared across any number of backend hosts/replicas."""

    backend = "redis"

    def __init__(self, url: str | None = None, client=None, prefix: str = "rag:rate"):
        if client is None:
            import redis
            client = redis.Redis.from_url(
                url or os.getenv("REDIS_URL", ""), decode_responses=True,
                socket_timeout=2, socket_connect_timeout=2)
        self._redis = client
        self._prefix = prefix

    def ping(self) -> bool:
        return bool(self._redis.ping())

    def check(self, request: Request, bucket: str, per_minute: int) -> None:
        if per_minute <= 0:
            return
        now = time.time()
        window = int(now // 60)
        key = f"{self._prefix}:{bucket}:{client_ip(request)}:{window}"
        pipe = self._redis.pipeline(transaction=True)
        pipe.incr(key)
        pipe.pexpire(key, 61_000)          # keys are per window minute; expire shortly after
        count = int(pipe.execute()[0])
        if count > per_minute:
            retry = max(1, int(60 - (now % 60)) + 1)
            raise HTTPException(429, f"Too many requests: limit is {per_minute} per minute. Retry in {retry} s.",
                                headers={"Retry-After": str(retry)})


def make_rate_limiter(store):
    """Redis when REDIS_URL is configured and reachable, else the database
    limiter. A Redis outage falls back to the database rather than disabling
    rate limits; REDIS_URL itself is never printed (it may contain a password)."""
    url = os.getenv("REDIS_URL", "").strip()
    if url:
        try:
            limiter = RedisRateLimiter(url)
            limiter.ping()
            print("Rate limiting: Redis")
            return limiter
        except Exception as exc:
            print(f"WARNING: Redis rate limiter unavailable ({type(exc).__name__}); "
                  "falling back to database rate limiting")
    return RateLimiter(store)


def limit_chat(request: Request) -> None:
    request.app.state.rate_limiter.check(request, "chat", _int("RATE_LIMIT_CHAT", 30))


def limit_upload(request: Request) -> None:
    request.app.state.rate_limiter.check(request, "upload", _int("RATE_LIMIT_UPLOAD", 60))


def limit_auth(request: Request) -> None:
    """Login/registration attempts per client per minute (brute-force guard)."""
    request.app.state.rate_limiter.check(request, "auth", _int("RATE_LIMIT_AUTH", 30))


def check_query(query: str) -> str:
    query = (query or "").strip()
    if not query:
        raise HTTPException(400, "Query must not be empty")
    if len(query) > max_query_chars():
        raise HTTPException(400, f"Query too long: at most {max_query_chars()} characters")
    return query


def require_admin_if_configured(request: Request) -> None:
    """Destructive document actions need the admin key once one is configured
    (or a signed-in platform admin)."""
    from backend import auth                      # local import: auth imports fastapi only

    user = auth.user_from_request(request)
    if user and user.get("is_platform_admin"):
        return
    expected = os.getenv("ADMIN_API_KEY", "")
    if not expected:
        return
    given = request.headers.get("x-admin-key", "")
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(401, "This action needs the admin key (X-Admin-Key)")


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
NO_STORE_PREFIXES = ("/admin", "/sessions", "/shared", "/upload/documents")
