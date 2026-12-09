"""Run the whole app without Docker or nginx: web UI + API on one port.

    uv run uvicorn scripts.dev_server:app --port 8010
    -> chat  http://127.0.0.1:8010/          admin  http://127.0.0.1:8010/admin.html

Like nginx in Docker, requests to /api/... go to the backend with /api removed,
everything else is served from web/. Data goes to ./documents, ./chroma and
./data of the folder you start it in.
"""
import os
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
            message["headers"] = [*message.get("headers", []), (b"content-security-policy", CSP.encode())]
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
        if inner.startswith("/admin"):
            # Dev convenience: inject X-Admin-Key so the admin page needs no key.
            # The key stays server-side; only this local dev proxy does this.
            admin_key = os.environ.get("ADMIN_API_KEY", "")
            headers = [(k, v) for (k, v) in scope.get("headers", []) if k != b"x-admin-key"]
            if admin_key:
                headers.append((b"x-admin-key", admin_key.encode()))
            scope = {**scope, "headers": headers}
        return await backend(scope, receive, send)
    return await serve_static(scope, receive, send)
