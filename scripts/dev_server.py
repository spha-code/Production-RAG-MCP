"""Run the whole app without Docker or nginx: web UI + API on one port.

    uv run uvicorn scripts.dev_server:app --port 8010
    -> chat  http://127.0.0.1:8010/          admin  http://127.0.0.1:8010/admin.html

Like nginx in Docker, requests to /api/... go to the backend with /api removed,
everything else is served from web/. Data goes to ./documents, ./chroma and
./data of the folder you start it in.
"""
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from backend.app import app as backend

WEB = Path(__file__).resolve().parent.parent / "web"
static = StaticFiles(directory=WEB, html=True)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        return await backend(scope, receive, send)       # model loading, indexing, DB
    path = scope.get("path", "")
    if path == "/api" or path.startswith("/api/"):
        inner = path[4:] or "/"
        scope = {**scope, "path": inner, "raw_path": inner.encode()}
        return await backend(scope, receive, send)
    return await static(scope, receive, send)
