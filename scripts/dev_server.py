"""Run the whole app without Docker or nginx: web UI + API on one port.

    uv run uvicorn scripts.dev_server:app --port 8010
    -> chat  http://127.0.0.1:8010/          admin  http://127.0.0.1:8010/admin.html

Like nginx in Docker, requests to /api/... go to the backend with /api removed,
everything else is served from web/. Data goes to ./documents, ./chroma and
./data of the folder you start it in.
"""
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import PlainTextResponse

from backend.app import app as backend

WEB = Path(__file__).resolve().parent.parent / "web"
static = StaticFiles(directory=WEB, html=True)

# Same Content-Security-Policy as nginx in Docker, so problems show up here too.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'")


async def serve_static(scope, receive, send):
    async def send_with_csp(message):
        if message["type"] == "http.response.start":
            # Revalidate static files every time: browsers otherwise keep an old
            # index.html/script.js after a deploy (the ?v= query only bumps assets).
            headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
            message["headers"] = [*headers, (b"content-security-policy", CSP.encode()),
                                  (b"cache-control", b"no-cache")]
        await send(message)
    try:
        await static(scope, receive, send_with_csp)
    except HTTPException as e:                      # e.g. favicon.ico: a 404, not a 500
        await PlainTextResponse(e.detail, status_code=e.status_code)(scope, receive, send)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        return await backend(scope, receive, send)       # model loading, indexing, DB
    path = scope.get("path", "")
    if path == "/api" or path.startswith("/api/"):
        inner = path[4:] or "/"
        scope = {**scope, "path": inner, "raw_path": inner.encode()}
        # No key injection here: the admin page must send X-Admin-Key itself.
        # A tunnel to this port must not expose sessions and traces to anyone
        # with the URL, so the browser is authenticated exactly as in Docker.
        return await backend(scope, receive, send)
    return await serve_static(scope, receive, send)
