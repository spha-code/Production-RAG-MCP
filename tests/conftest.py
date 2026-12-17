# tests/conftest.py
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import sign_in  # noqa: E402

from backend.app import app
from backend.routes.upload import documents_metadata


@pytest.fixture(autouse=True)
def no_web_search_by_default(monkeypatch):
    """No DuckDuckGo calls in the suite: tests that exercise web search turn it
    on and patch backend.web_search.search themselves. Autouse so tests that
    boot the app without the `client` fixture are covered too."""
    monkeypatch.setenv("WEB_SEARCH_ENABLED", "false")
    # No real network calls from web-search page fetching or deterministic tools
    # unless a test enables them and mocks the fetchers.
    monkeypatch.setenv("WEB_FETCH_PAGES", "false")
    monkeypatch.setenv("TOOLS_ENABLED", "false")
    # Connector syncs in tests are triggered explicitly (sync endpoint or
    # run_due_once), never by a timer firing mid-test.
    monkeypatch.setenv("CONNECTOR_POLL_SECONDS", "3600")
    # Never let a developer's real PostgreSQL/Redis URLs redirect the test
    # suite. Tests for those backends opt in explicitly (test_postgres_store.py).
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    # Local document storage by default; S3 tests opt in explicitly.
    monkeypatch.setenv("STORAGE_BACKEND", "local")


def _prepare_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # The developer's .env may define ADMIN_API_KEY, which would make destructive
    # endpoints demand a header in every test. Unset it here: tests that need the
    # admin key set it themselves with monkeypatch.setenv.
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    documents_metadata.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Run the real app inside an empty temp folder, signed in as the workspace
    owner (first account -> platform admin of the default workspace).

    The app uses relative paths (./chroma, ./documents), so changing the
    working directory keeps tests away from your real database and uploads.
    The real embedding model is used (it's local and cached after first run).
    """
    _prepare_tmp(tmp_path, monkeypatch)
    with TestClient(app) as c:
        sign_in(c)
        yield c
    documents_metadata.clear()


@pytest.fixture
def anon_client(tmp_path, monkeypatch):
    """Same isolated app, but nobody is signed in (for auth/isolation tests)."""
    _prepare_tmp(tmp_path, monkeypatch)
    with TestClient(app) as c:
        yield c
    documents_metadata.clear()


@pytest.fixture
def mock_llm():
    """Replace the Gemini call so tests never hit the network or use quota."""
    # Follow-up rewriting also calls the LLM: keep the question as it is.
    with patch("backend.app.ask_llm") as mocked_ask,          patch("backend.app.rewrite_query", side_effect=lambda history, q: q),          patch("backend.app.stream_llm", side_effect=lambda *a, **k: iter(["Mocked ", "Gemini ", "Response"])):
        mocked_ask.return_value = "Mocked Gemini Response"
        yield mocked_ask
