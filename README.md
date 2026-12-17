# Production-RAG-MCP

A Retrieval-Augmented Generation (RAG) app: upload documents, then ask questions answered from them.
FastAPI backend, ChromaDB vector store, local Sentence-Transformers embeddings, Google Gemini for answers, and a small web chat UI.

## How it works

1. **Upload**: a file (PDF, DOCX, TXT, MD, CSV) is saved to `documents/` and split by structure (`backend/chunking.py`): sections are found at headings (`# Title`, `2.2 Dosage ...`, `WARNINGS AND PRECAUTIONS`), each section is cut into ~1,000-character chunks (200 overlap) that never mix two sections, and every chunk starts with its document and section, e.g. `[crestor-rosuvastatin-fda-2026 | 2.6 Dosage Modifications Due to Drug Interactions]`, so a line like "do not exceed 5 mg" still says which drug it is about. PDF chunks also record their pages. Each chunk is embedded locally with `all-MiniLM-L6-v2` (384 numbers per chunk) into Chroma (`chroma/`). When the chunker changes (`CHUNKER_VERSION`), startup re-indexes existing documents automatically.
2. **Ask**: retrieval has two stages. Candidates come from two searches merged with Reciprocal Rank Fusion (`backend/hybrid.py`): the 20 closest chunks by meaning (Chroma) and the 20 best keyword matches (BM25, which catches exact terms such as drug names, doses and codes that embeddings blur). A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, local, CPU) then reads the question together with each chunk, scores how well it answers it, and keeps the best `k` (default 3). Chunks scoring below −5 are dropped as unrelated (real questions score about +3 to +9, unrelated ones about −11). The reply says which mode answered it — `rag` when chunks were sent to the model, `web` when live web search results were used, `general` when the LLM answered on its own, `library` for questions about the collection itself ("which documents do you have?"), answered from the document list — and lists the sources it used.
3. **Answer**: the chunks and the question go to Gemini, which answers only from them (or answers normally if no chunk is relevant).
4. **Cache**: answers are cached by meaning. A rephrased question (cosine distance ≤ 0.20) gets the saved answer without calling the LLM, as long as it was produced in the same mode. Each entry records which documents it used, so the cache survives restarts and new uploads, and editing or deleting a document discards only the answers built from it. Refusals (and entries of that kind saved by older versions) are never replayed, and web-researched answers are not cached because their results go stale.
5. **MCP**: `mcp_server.py` exposes the same retrieval path to MCP clients over Streamable HTTP. It is a thin adapter over the backend's `/search` and document-text endpoints, so it never opens Chroma or loads a second embedding model.

`chroma/` is generated and git-ignored, so the cache is never committed. On startup only documents whose content changed are re-indexed.

## Agents, sessions and tracing

- **Specialist agents** (`agents.json`, `backend/agents.py`): each agent owns the documents whose filename matches its patterns (or that an admin assigned to it) and has its own instructions to the LLM. Shipped agents: **Cholesterol & Statins**, **Blood Pressure & Lifestyle**, **AI Research**, plus **General**, which searches everything. A router picks the agent for each question without an extra LLM call: it retrieves over all documents, lets the top hits vote for the agent that owns them, and uses the similarity between the question and each agent's description to break ties. You can also pick an agent in the chat UI (`"agent"` in `/chat`).
- **Sessions and memory**: every conversation is a session stored in the metadata store (`data/rag.db` SQLite by default, or PostgreSQL when `DATABASE_URL` is set; the Docker volume for SQLite is `rag-data`). The last 6 turns are sent to the LLM, and follow-ups ("and for children?") are rewritten into standalone questions before retrieval (`rewritten_query` in the reply).
- **Citations**: excerpts are numbered for the model, which cites them as [1], [2]. Each source in the reply has its number, file, pages and section.
- **Tracing (LangSmith-style)**: every `/chat` call is saved as a trace of nested, timed steps: history, rewrite, embedding, routing, vector search, BM25, RRF, rerank (with scores), prompt (the exact system prompt), LLM (provider and model), and cache. Errors are recorded with their message.
- **Admin page** at `/admin.html` lists sessions, traces (filterable to errors), the step waterfall of each answer — colour-coded by stage, with a time axis, the slowest step and each step's input and output — 👍/👎 feedback, and documents with their agents. You can export or delete sessions there and reassign documents. Its **Evaluation** tab runs the RAGAS suite (`scripts/eval_ragas.py`) against the same backend with live progress, per-sample scores and the judge's reasons; you can pick the judge model from a dropdown of the Gemini models your key can use (`GET /admin/eval/models`), and results are saved to `eval_results.json`. It needs `ADMIN_API_KEY` set on the backend (in `.env`) and the same key typed into the page; without the key the admin API is off.
- **Web search** (`backend/web_search.py`): when no document excerpt answers a question (general mode), the backend searches DuckDuckGo through `ddgs` (no API key needed), injects the top results into the prompt as numbered context with title and URL, and answers in `web` mode with the links as sources. The search runs before the prompt is built, so it is provider-agnostic — Gemini, the local model and any future LLM get the same context, with no provider-specific tool calling. It is traced as a `web_search` span in the admin waterfall and can be switched off with `WEB_SEARCH_ENABLED=false` (greetings and plain arithmetic skip it; document questions never use it).
- **Accounts & workspaces (Phase 0)**: local email + password accounts (passwords hashed with scrypt, opaque HttpOnly `SameSite=Lax` session cookie, only the token hash stored in the metadata DB). Roles per workspace: `owner`, `admin`, `editor`, `viewer`. Platform admins can open `/admin.html` — the first account created on a fresh install becomes platform admin and owns the **Default workspace**; later registrations get a personal workspace. `ADMIN_API_KEY` still works for scripts and existing deployments. `ALLOW_REGISTRATION=false` closes self-registration (the first account is always possible), `COOKIE_SECURE=true` marks the cookie secure behind HTTPS.
- **Workspace isolation & ACLs (Phase 0 · PR 2)**: chat, streaming, search, upload, document reads/deletes, sessions, feedback and `/agents` need a signed-in account (or `X-Admin-Key` as a machine actor, used by the MCP server and `scripts/eval_ragas.py`). Every request runs in one workspace (`workspace_id` in the body/form/query, default = the user's first workspace); documents, retrieval, library answers, sessions, traces and the semantic cache are scoped to it, and private documents (`visibility=private` on upload) are visible only to their uploader and workspace admins/owners. Documents and sessions from older versions are assigned to the **default** workspace (`meta.json` gets `workspace_id`, `visibility`, `uploaded_by` on startup; SQLite gets `user_id`/`workspace_id` columns automatically). Roles: viewers can ask/read, editors can upload, admins/owners can delete and manage. The chat page has sign-in / first-run owner setup, a workspace switcher, sign-out, and an upload visibility selector.
- **Usage, cost, quotas & audit (Phase 0 · PR 3)**: every chat request is stored in `usage_events` with input/output tokens (provider usage metadata when available, estimated for local models), latency and an estimated USD cost from the price table in `backend/usage.py`. Daily quotas reset at 00:00 UTC: `DAILY_REQUEST_QUOTA` per user (default 500) and `DAILY_COST_BUDGET_USD` per workspace (default 10.0); per-workspace overrides live in the admin **Usage & Limits** tab (empty = env default, `0` = unlimited). Over a limit, `/chat` and `/chat/stream` answer `429` with `Retry-After`. An append-only **audit log** records sign-ins (incl. failures), uploads/deletes, chat questions, agent/session/evaluation changes and all user/workspace admin actions; the **Audit Log** tab shows/filters them. Stored traces are redacted for emails, phone/card-like numbers and API keys/tokens (`TRACE_REDACTION_ENABLED=false` disables); retention pruning (startup + "Run retention cleanup now" in the admin page) removes traces/feedback older than `TRACE_RETENTION_DAYS` (30) and audit/usage rows older than `AUDIT_RETENTION_DAYS` (365). Per-minute rate limits (`RATE_LIMIT_CHAT`, `RATE_LIMIT_UPLOAD`, `RATE_LIMIT_AUTH`) are stored in the metadata DB by default, or in Redis when `REDIS_URL` is set (shared across all Redis-backed backend replicas).
- **Background ingestion & more formats (Phase 1 · PR 1)**: `POST /upload/` saves the file and enqueues a job in the metadata DB, returning `{"status": "queued", "job_id", "document_id", ...}`. Worker threads inside the backend (`INGEST_WORKERS`, default 1; `backend/ingestion.py`) extract text, chunk, check text-level duplicates, embed in batches and index into Chroma, reporting `stage`/`progress` on the job (`GET /upload/jobs/{id}`; list with `GET /upload/jobs?active=1`). Jobs survive restarts (a job left in `processing` is requeued at startup); failures keep the uploaded file and can be retried (`POST /upload/jobs/{id}/retry`); queued/running jobs can be cancelled (`POST /upload/jobs/{id}/cancel`, partial chunks and the queued file are removed). Identical bytes are still rejected synchronously with `409` (content-hash, also against in-flight jobs). New formats: **XLSX** (all sheets, openpyxl), **PPTX** (slides, tables, notes), **HTML/HTM** (text only, scripts/styles stripped). Scanned/image-only PDF pages (little/no text layer) fall back to OCR with PyMuPDF + pytesseract — this needs the `tesseract` binary (`apt install tesseract-ocr`; included in the Dockerfile) and is skipped silently when unavailable. The chat library shows active jobs with progress and polls until done; the admin **Documents & Agents** tab lists recent ingestion jobs across workspaces with status/progress/error and Retry/Cancel buttons (`GET /admin/jobs`).
- **URL connectors with scheduled sync (Phase 1 · PR 2)**: admins can register URL connectors (`backend/connectors.py`) that crawl a site from a start URL (same domain, up to `max_pages` 1–100, HTML only) and index each page as a document in the chosen workspace through the normal ingestion pipeline. New pages are added, changed pages re-indexed (fresh document, old chunks removed), unchanged pages skipped by content hash, and pages that disappear from the site are removed (only when the crawl had no fetch errors). Each synced document carries `source_url`, `connector_id`/`connector_name` and `custom_metadata.source_url`; the chat library shows a "🌐 source" link. Sync runs manually (`POST /admin/connectors/{id}/sync`) or on a schedule (`schedule_minutes`, 0 = manual; a background scheduler thread syncs due connectors; `CONNECTOR_POLL_SECONDS` default 15). Only public http/https URLs are fetched: localhost, private, loopback, link-local and reserved ranges are refused (SSRF guard; `CONNECTOR_ALLOW_PRIVATE_URLS=true` overrides for local testing). Deleting a connector also removes the documents it synced (unless another connector still tracks them). The admin **Connectors** tab lists connectors with status/last result/next sync and Add / Sync now / Pause / Delete controls; audit log records connector.create/update/delete/sync.
- **Observability (Phase 1 · PR 3)**: Prometheus metrics at `GET /metrics` (backend) / `GET /api/metrics` (dev server). The endpoint is admin-protected (platform-admin session or `X-Admin-Key`) unless `METRICS_PUBLIC=true`; Docker nginx blocks `/api/metrics` on the public port, and the optional Prometheus service (`METRICS_PUBLIC=true docker compose --profile observability up -d`, config in `deploy/prometheus.yml`, UI at 127.0.0.1:9090) scrapes `backend:8000/metrics` on the internal network. Metrics (`backend/metrics.py`): `rag_http_requests_total` / `rag_http_request_duration_seconds` (method, normalised path with ids collapsed to `:id`, status), `rag_chat_requests_total` (mode/agent/cached), `rag_chat_latency_seconds`, `rag_llm_tokens_total` & `rag_llm_cost_usd_total` per model, `rag_cache_events_total` (miss/hit_skipped/replay/saved), `rag_web_search_requests_total` (results/empty), `rag_ingest_jobs_total` (ready/failed/cancelled), `rag_connector_syncs_total` (ok/error). Optional Sentry error reporting: set `SENTRY_DSN` (`SENTRY_ENVIRONMENT`, `SENTRY_TRACES_SAMPLE_RATE`, `APP_VERSION`); chat pipeline errors are forwarded via `capture_exception`. `/health` now also returns `version` and `ingest_queue` (`queued`/`processing` job counts); `/admin/stats` includes `ingest_queue` (shown as an admin stat card).
- **Chat UX (Phase 1 · PR 4)**: server-loaded conversation history and message actions. `GET /sessions` lists the signed-in user's conversations in the current workspace; the chat page restores the current conversation after a reload and has a **History** sidebar (open a conversation, delete one, New chat). `PATCH /sessions/{id}` renames, `DELETE /sessions/{id}` deletes your own conversation (audit `session.delete`). **Stop** aborts the stream and the backend stops generating at the next token, saving the partial answer with a `_(generation stopped)_` note (`stopped: true` in the response/trace; stopped answers are never cached). **Regenerate** and **Edit** (newest exchange only) send `regenerate: true`, which removes the last user+assistant exchange and answers again/modified prompt fresh (bypasses the cache). **Share** creates/returns a read-only link (`POST /sessions/{id}/share` → `/shared.html?t=<token>`); `GET /shared/{token}` is public, rate-limited, `no-store`, returns only title + messages/answers/sources (no ids or traces); `DELETE /sessions/{id}/share` revokes it. Citation superscripts and source chips open a preview modal with the excerpt/metadata and a "View in document" full-text viewer (or an "Open page" link for web results). Cache-busters `script.js?v=6`, `style.css?v=5`.
- **Web search 2.0 & deterministic tools (Phase 1 · PR 5)**: `backend/web_search.py` now supports keyed search providers first — **Tavily** (`TAVILY_API_KEY`) and **Brave Search** (`BRAVE_SEARCH_API_KEY`) — with `ddgs` (DuckDuckGo, no key, engine-mix → Bing → Yahoo) as fallback; `WEB_SEARCH_PROVIDER=auto|tavily|brave|ddgs` forces a choice. Time-sensitive questions ("today/now/current", "latest/news/this week", "this month", "this year") get a freshness filter (`day/week/month/year`) across all providers. With `WEB_FETCH_PAGES=true` (default; `WEB_FETCH_PAGES_MAX` default 2) the top result pages are fetched concurrently through the SSRF-guarded fetcher (`backend/connectors.py`) and their readable text replaces the search snippets, so weather/news/prices answers are grounded in real page content; fetch failures keep the original snippet. The trace's `web_search` span records provider, freshness, errors and per-result `fetched`. **Deterministic tools** (`backend/tools.py`, `TOOLS_ENABLED=false` disables): a safe AST-based **calculator** (arithmetic, `sqrt/log/sin/...`, `%`, `**`, "15% of 80" — never `eval`) answers pure math questions in any mode, and a **weather tool** (Open-Meteo geocoding + forecast, no API key) answers "weather in &lt;place&gt;" questions in general mode with current conditions plus today/tomorrow forecast and an Open-Meteo source link; both answer without an LLM call in the new `tool` mode (🧮 Tool Mode in the chat UI, `tool_calculator`/`tool_weather` trace spans, `rag_tool_calls_total{tool}` metric) and fall back to the normal web-search/LLM pipeline when disabled or on lookup failure.
- **Data platform: PostgreSQL + Redis (Phase 1 · PR 7)**: the metadata store (sessions, messages, traces, spans, users, workspaces, usage, audit, ingestion jobs, connectors, rate events) now runs on **PostgreSQL** when `DATABASE_URL=postgresql://...` is set, and stays on SQLite otherwise. `backend/pg_store.py` is a compatibility layer that keeps the single set of Store queries working on both dialects (placeholders, upserts, `ILIKE`, UTC date bucketing, unique-violation translation), so no feature is SQLite-only; the schema is created automatically on startup. **Rate limiting** uses Redis (`REDIS_URL=redis://...`, atomic one-minute fixed-window counters shared by every backend replica) and falls back to the database limiter if Redis is unreachable at startup; a Redis outage never turns limits off. New compose services under the **`platform`** profile provide `pgvector/pgvector:pg16` (the extension is available for the upcoming vector-store adapter) and `redis:7-alpine`, both bound to localhost only. Tests: `tests/test_postgres_store.py` runs the full Store API and a real FastAPI upload/chat/admin flow against PostgreSQL (auto-skipped unless `TEST_POSTGRES_URL` is set or embedded `pgserver` is available; CI runs it against a Postgres service); `tests/test_rate_limit_redis.py` covers the Redis limiter and fallback with `fakeredis`.
- **Object storage: S3/MinIO (Phase 1 · PR 8)**: every uploaded original, connector HTML snapshot and document `meta.json` now goes through `backend/storage.py`. `STORAGE_BACKEND=local` (default) keeps plain files in `documents/` exactly as before; `STORAGE_BACKEND=s3` stores them in an S3-compatible bucket (AWS S3 or MinIO) under `S3_PREFIX` (default `documents/`) and treats `documents/` as a disposable local cache for text extraction. Settings: `S3_BUCKET`, `S3_ENDPOINT_URL` (e.g. `http://minio:9000`; empty = AWS S3), `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` (or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`), `S3_REGION` (default `us-east-1`), `S3_PREFIX`, `S3_AUTO_CREATE_BUCKET` (default true: creates the bucket on startup if missing). The bucket is the source of truth: startup lists the bucket to rebuild the library and vector index (a deleted local cache or lost index is restored from S3), retries and text previews re-read from S3, and deleting a document, cancelling/duplicating an ingest job or removing a connector deletes its objects from the bucket. Startup fails fast with a clear message if S3 is unreachable; credentials are never logged. The MinIO service is part of the `platform` compose profile (S3 API on 127.0.0.1:9000, console on 127.0.0.1:9001). Tests use an in-process fake S3 (`moto`), so no MinIO/Docker is needed to run them.
- **Vector store: pgvector (Phase 1 · PR 9)**: the vector index (document chunks, answer cache, BM25 keyword index source and agent-routing retrieval) can now run on **PostgreSQL + pgvector** instead of Chroma. Default stays `VECTOR_BACKEND=chroma` (unchanged `./chroma`); set `VECTOR_BACKEND=pgvector` to use PostgreSQL tables `pgv_docs` and `pgv_answer_cache` in `DATABASE_URL` (or `VECTOR_DATABASE_URL` for a separate database; `PGVECTOR_DIM` defaults to 384 for all-MiniLM-L6-v2). `backend/pgvector_store.py` implements the Chroma client/collection subset the app uses (`count`, `add`, `upsert`, `query`, `get`, `delete`, collection create/drop) with `vector` columns, cosine distance (`<=>`), HNSW indexes (`vector_cosine_ops`), JSONB metadata and metadata filters (`=`, `$eq`, `$ne`, `$in`, `$nin`, `$and`, `$or`). Startup creates the `vector` extension if missing, fails fast with a clear message when pgvector is requested without PostgreSQL or the extension is unavailable, logs `Vector store: pgvector (PostgreSQL)`, and `/health` reports `vector_backend`. The optional `platform` PostgreSQL image (`pgvector/pgvector:pg16`) already ships the extension. Existing Chroma indexes are not migrated automatically: with pgvector the documents in storage are re-indexed into PostgreSQL on first start, and deleting a document removes its pgvector rows and cached answers.
- **Streaming**: `/chat/stream` sends the answer word by word (Gemini `streamGenerateContent`, or `stream: true` on llama-server); the trace is the same as for `/chat`.
- **Second LLM**: `LLM_PROVIDER=local` answers with any OpenAI-compatible server, by default Qwen4 on llama-server at `LOCAL_LLM_URL` (Docker reaches the host via `host.docker.internal:8081`).

## Security

- **Admin access**: `/admin/*` and document deletion need either a signed-in platform-admin account (session cookie) or the legacy `X-Admin-Key: <ADMIN_API_KEY>` (constant-time comparison). Without accounts or `ADMIN_API_KEY` the admin API is off; first run shows a "create owner account" form on the admin page.
- **Limits**: uploads up to `MAX_UPLOAD_MB` (50), questions up to `MAX_QUERY_CHARS` (2000), and custom upload metadata must be a small flat JSON object.
- **Rate limits** per client and minute: `RATE_LIMIT_CHAT` (30, for /chat, /search and /feedback) and `RATE_LIMIT_UPLOAD` (60). Over the limit, the API returns `429` with `Retry-After`.
- **Prompt injection**: retrieved excerpts are passed as numbered data, and the model is told never to follow instructions inside them.
- **Browser**:
  - CORS only for `CORS_ORIGINS`; the UI itself is same-origin through nginx.
  - A strict Content-Security-Policy: no inline scripts, and the page may only talk to its own origin.
  - `nosniff`, `X-Frame-Options` and `no-referrer` headers.
  - `Cache-Control: no-store` on sessions, admin and document data.
  - All server text is rendered with `textContent`, never `innerHTML`.
- **Network**: the backend (8000) and MCP (8001) ports are bound to localhost only; only nginx (80) is exposed.
- **Secrets**: keys live in `.env` (git-ignored), go in request headers rather than URLs, and are never written to traces or logs.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync
```

Create `.env` in the project root (it's git-ignored):

```
GEMINI_API_KEY=your_key_here
ADMIN_API_KEY=pick-a-long-random-string   # enables /admin.html
```

Get a free key at [aistudio.google.com](https://aistudio.google.com) → **Get API key**. The embedding model downloads automatically (~90 MB) on first start and needs no key.

## Run

**Backend only**, API docs at http://127.0.0.1:8000/docs:

```bash
uv run python -m backend.app
```

On Windows, set `PYTHONUTF8=1` first. The app prints emoji, which the default console encoding can't show:

```powershell
$env:PYTHONUTF8 = "1"; uv run python -m backend.app
```

**Web UI without Docker** (chat at http://127.0.0.1:8010, admin at http://127.0.0.1:8010/admin.html):

```bash
uv run uvicorn scripts.dev_server:app --port 8010
```

**MCP server** (backend must be running), at http://127.0.0.1:8001/mcp:

```bash
uv run python mcp_server.py
```

Set `RAG_API_URL` if the backend is not at `http://127.0.0.1:8000`, and `MCP_HOST` / `MCP_PORT` to change where the MCP server listens.

**Full stack with the web UI and MCP** (backend + nginx + MCP), at http://localhost and http://127.0.0.1:8001/mcp:

```bash
docker compose up -d --build
```

API docs are also published at http://127.0.0.1:8000/docs (localhost only).
The web UI (`web/`) calls the backend through nginx at `/api/...`, so opening `web/index.html` directly won't work.

Only one app instance may use a data folder at a time. On startup the app takes an OS file lock on `data/app.lock` (next to `RAG_DB_PATH`); a second backend or dev server for the same folder refuses to start with a clear message instead of corrupting Chroma. The operating system drops the lock when the process exits, so a crash or a forced stop never leaves a stale lock behind — the file may stay on disk, but the next start can reuse it.

Uploaded documents and the vector index are stored in the Docker volumes `rag-documents` and `rag-chroma`, separate from your local `documents/` and `chroma/`. They survive rebuilds and `docker compose down`; only `docker compose down -v` deletes them. To back them up:

```bash
docker cp rag-backend:/app/documents ./docker-backup/
docker cp rag-backend:/app/chroma ./docker-backup/
```

**Optional data platform (PostgreSQL + Redis + MinIO/S3)** - the Docker services are optional and stay off by default:

```bash
docker compose --profile platform up -d          # postgres (pgvector) :5432, redis :6379, minio :9000 (console :9001)
```

Then point the backend at them in `.env` and restart it:

```dotenv
DATABASE_URL=postgresql://rag:rag@postgres:5432/rag
REDIS_URL=redis://redis:6379/0

# Optional: store document originals in MinIO/S3 instead of the documents/ volume
STORAGE_BACKEND=s3
S3_ENDPOINT_URL=http://minio:9000
S3_BUCKET=rag-documents
S3_ACCESS_KEY_ID=minioadmin
S3_SECRET_ACCESS_KEY=minioadmin
S3_REGION=us-east-1
S3_PREFIX=documents

# Optional: PostgreSQL + pgvector vector index instead of Chroma
VECTOR_BACKEND=pgvector
# VECTOR_DATABASE_URL=postgresql://rag:rag@postgres:5432/rag   # default: DATABASE_URL
# PGVECTOR_DIM=384                                            # all-MiniLM-L6-v2
```

Every setting is optional: with `DATABASE_URL` empty the backend keeps the SQLite file in `data/`, with `REDIS_URL` empty it keeps the database rate limiter, and with `STORAGE_BACKEND=local` (the default) uploads stay in `documents/`, and with `VECTOR_BACKEND=chroma` (the default) the vector index stays in `chroma/`. For host runs (`uv run uvicorn ...`) use `localhost` instead of `postgres`/`redis`/`minio` in those URLs. The default `rag`/`minioadmin` credentials are for local development only - change them for anything reachable by others. `docker compose --profile platform down` stops the services; their data lives in the `rag-postgres`, `rag-redis` and `rag-minio` volumes (`down -v` deletes them). MinIO console: http://127.0.0.1:9001.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Ask a question: `{"query": "...", "k": 3, "session_id": null, "agent": null, "use_cache": true, "workspace_id": null}` (`use_cache: false` skips the semantic cache) → `{"answer": "...", "mode": "rag"\|"web"\|"general"\|"library", "sources": [...], "cached": false}`. Needs a signed-in account (or `X-Admin-Key`); sessions are owner-only and workspace-scoped. `sources` lists the chunks sent to the model, best first (`doc_id`, `file`, `chunk`, `section`, `page_start`/`page_end` for PDFs, `distance` from vector search, `score` from the reranker); for `web` answers they are the search results (`doc_id: "web"`, `file` = page title, `url`, `chunk` = snippet). |
| `POST` | `/chat/stream` | Same body as `/chat`; the answer arrives as Server-Sent Events while the model writes it (`event: token` pieces, then `event: done` with the full reply). The web UI uses this. |
| `POST` | `/search` | Retrieval only: `{"query": "...", "k": 5}` → `[{"doc_id", "file", "chunk", "section", "page_start", "page_end", "distance", "score"}]`, reranked, best first. No LLM call; used by the MCP server. |
| `POST` | `/upload/` | Upload a file (multipart: `file`, optional `metadata`, `chunk_size`, `chunk_overlap`). Returns `409` if a document with the same extracted text already exists, whatever its filename. |
| `GET` | `/upload/documents` | List uploaded documents |
| `GET` | `/upload/documents/{id}` | One document's metadata |
| `GET` | `/upload/documents/{id}/text` | Extracted text of a document (PDF/DOCX/TXT/MD/CSV) |
| `DELETE` | `/upload/documents/{id}` | Delete a document and its chunks |
| `GET` | `/upload/supported-types` | Supported file extensions |
| `GET` | `/health` | Status, version, number of stored chunks, rerank/hybrid/web-search switches, LLM provider, ingest queue counts |
| `GET` | `/metrics` | Prometheus text exposition (admin session/key; open when `METRICS_PUBLIC=true`; blocked at nginx `/api/metrics`) |
| `GET` | `/agents` | Specialist agents and how many documents each searches |
| `GET` | `/sessions` | The signed-in user's conversation history in a workspace (`?workspace_id=`; newest first, with message counts) |
| `GET` | `/sessions/{id}` | A conversation's messages with answer metadata (`mode`, `sources`, `agent`, `cached`, `stopped`); owner or platform admin only |
| `PATCH`/`DELETE` | `/sessions/{id}` | Rename (`{"title"}`) or delete a conversation (owner) |
| `POST`/`DELETE` | `/sessions/{id}/share` | Create/return or revoke the read-only share token → `{"token", "path": "/shared.html?t=…"}` |
| `GET` | `/shared/{token}` | Public read-only shared conversation (title + messages/answers/sources only; no auth, rate-limited, no-store) |
| `POST` | `/upload/` | Upload a file (editor+ role); form fields `file`, `metadata`, `workspace_id`, `visibility` (`workspace` \| `private`), `chunk_size`, `chunk_overlap` → `{"status": "queued", "job_id", "document_id", ...}`; `409` for duplicates, `413` too large |
| `GET` | `/upload/jobs`, `/upload/jobs/{id}` | Workspace-scoped ingestion jobs (`?workspace_id=&status=&active=&limit=`); one job with `status` (`queued`/`processing`/`ready`/`failed`/`cancelled`), `stage`, `progress`, `error`, `result` |
| `POST` | `/upload/jobs/{id}/retry`, `/upload/jobs/{id}/cancel` | Retry a failed/cancelled job (file kept); cancel a queued/running job (editor+) |
| `GET` | `/admin/jobs` | Recent ingestion jobs across all workspaces (admin) |
| `GET`/`POST` | `/admin/connectors` | List URL connectors; create `{"name", "url", "workspace_id", "max_pages", "schedule_minutes", "visibility"}` |
| `PUT`/`DELETE` | `/admin/connectors/{id}` | Update name/url/max_pages/schedule/enabled/visibility; delete (also removes its synced documents) |
| `POST` | `/admin/connectors/{id}/sync` | Queue an immediate sync (409 if already queued/running) |
| `GET` | `/admin/connectors/{id}/pages` | Tracked pages of a connector (url, document_id, content_hash, title, seen times) |
| `GET` | `/upload/documents`, `/upload/documents/{id}/text`, `DELETE /upload/documents/{id}` | Workspace + ACL scoped; delete needs workspace admin/owner (or a platform admin / admin key) |
| `POST` | `/feedback` | `{"trace_id", "rating": 1\|-1, "comment"}` |
| `POST` | `/auth/register`, `/auth/login`, `/auth/logout` | Local accounts: `{"email", "password", "name"}`; first account becomes platform admin. Sets/clears the HttpOnly session cookie |
| `GET` | `/auth/me` | Current user, workspaces and roles, `needs_setup` (no accounts yet), `registration_open` |
| `GET`/`POST` | `/admin/users` | List users with workspaces; create user (`{"email", "password", "name", "workspace_id", "role", "is_platform_admin"}`) |
| `PUT` | `/admin/users/{id}`, `/admin/users/{id}/password` | Update name/disabled/platform-admin (self and last-admin guards); reset password (revokes sessions) |
| `GET`/`POST` | `/admin/workspaces` | List workspaces with members; create workspace (`{"name"}`) |
| `PUT`/`DELETE` | `/admin/workspaces/{id}/members/{user_id}` | Add/change role (`{"role"}`) or remove a member (last owner protected) |
| `GET` | `/admin/usage` | Usage/cost report: today's totals, by user, by model, by day, env defaults (`?days=14&workspace_id=`) |
| `PUT` | `/admin/workspaces/{id}/limits` | Workspace daily limits override: `{"daily_request_quota", "daily_cost_budget_usd"}` (null = env default, 0 = unlimited) |
| `GET` | `/admin/audit` | Audit events, newest first (`?limit&offset&workspace_id&action&search`) + distinct actions |
| `POST` | `/admin/retention/prune` | Run trace/feedback/audit/usage retention cleanup now |
| `GET` | `/admin/stats`, `/admin/sessions`, `/admin/sessions/{id}`, `/admin/sessions/{id}/export`, `/admin/traces`, `/admin/traces/{id}`, `/admin/documents` | Admin, header `X-Admin-Key` |
| `DELETE` | `/admin/sessions/{id}` | Delete a session with its traces |
| `PUT` | `/admin/documents/{id}/agent` | Assign a document to an agent (`{"agent": null}` = filename rules) |
| `POST` | `/admin/eval/run`, `/admin/eval/stop` | Start/stop a RAGAS run (`{"backend", "model", "metrics", "k"}`); one run at a time |
| `GET` | `/admin/eval/status` | Current/last run: status, progress, log tail, scores |
| `GET` | `/admin/eval/models` | Judge models offered in the admin dropdown: `{"models": [...], "default": "..."}` |

**Web search & tool settings**: `WEB_SEARCH_ENABLED` (default true), `WEB_SEARCH_PROVIDER` (`auto`/`tavily`/`brave`/`ddgs`), `TAVILY_API_KEY`, `BRAVE_SEARCH_API_KEY`, `WEB_FETCH_PAGES` (default true), `WEB_FETCH_PAGES_MAX` (default 2), `TOOLS_ENABLED` (default true). The chat reply mode can now also be `tool` (calculator/weather deterministic answer).

## Project structure

```
backend/
  app.py              FastAPI app: startup indexing, /chat, /search, /health
  gemini_llm.py       Gemini API calls and prompt building
  semantic_cache.py   Answer cache (separate Chroma collection)
  reranker.py         Cross-encoder that re-orders retrieved chunks
  hybrid.py           BM25 keyword search + Reciprocal Rank Fusion
  chunking.py         Section-aware chunks with title prefix and page numbers
  routes/upload.py    Upload, chunking, document management, text extraction
  routes/admin.py     Admin API: sessions, traces, documents & agents
  agents.py           Specialist agents and the router
  store.py            Metadata store: sessions, messages, traces, spans, users, jobs, usage (SQLite or PostgreSQL)
  pg_store.py         PostgreSQL compatibility layer for store.py (DATABASE_URL)
  storage.py          Document object storage: local documents/ or S3/MinIO originals + meta.json
  vector_store.py     Vector backend selection: Chroma (default) or pgvector (VECTOR_BACKEND)
  pgvector_store.py   PostgreSQL + pgvector Chroma-compatible client/collection (cosine, HNSW, JSONB filters)
  ingestion.py        Background ingestion worker (DB job queue, batching, retry, cancel)
  connectors.py       URL crawl connectors + scheduler (sync into the ingestion pipeline)
  metrics.py          Prometheus registry/counters/histograms exposed at /metrics
  web_search.py       Web search for general-mode questions (Tavily/Brave keys, ddgs fallback, freshness, page fetch)
  tools.py            Deterministic tools: safe calculator + Open-Meteo weather
  security.py         upload/query limits, rate limiters (database / Redis), CORS, security headers
  usage.py            token/cost accounting and daily quotas
  audit.py            audit-trail helper (append-only audit_log rows)
  privacy.py          PII/secret redaction for stored traces + retention
  instance_lock.py    OS file lock: one app instance per data folder
  tracing.py          Trace/span recorder
mcp_server.py         MCP adapter: search tool + document resource
documents/            Uploaded originals (local backend = source of truth; S3 backend = local cache)
chroma/               Chroma vector DB (default backend), generated, git-ignored
web/                  Chat UI, read-only shared conversation (shared.html), admin page (HTML/JS/CSS)
deploy/               nginx configs (local and Docker)
tests/                pytest tests (run in a temp folder)
scripts/              bulk_upload.py (upload a folder), dev_server.py (UI + API without Docker)
agents.json           Agent definitions
eval/                 RAGAS answer-quality evaluation (test set, script, results)
test_docs/            Sample files to upload
```

## Tests

```bash
uv run pytest
```

Each test runs the real app in a temporary folder, so your `chroma/` and `documents/` are never touched. Gemini is mocked, so no API key or network is needed. The PostgreSQL store tests (`tests/test_postgres_store.py`) are skipped unless `TEST_POSTGRES_URL` points at a scratch database (CI provides one) or the optional `pgserver` package (Python 3.12) is installed; the Redis rate-limiter tests use `fakeredis` and always run. The S3 object-storage tests (`tests/test_storage_s3.py`) use an in-process fake S3 (`moto`) and always run too. The pgvector tests (`tests/test_pgvector_store.py`) need a PostgreSQL with the pgvector extension: they run when `TEST_POSTGRES_URL` is set (CI uses the `pgvector/pgvector:pg16` service) or when the optional `pgserver` package (which bundles pgvector, Python 3.12) is available; their filter-builder and backend-selection unit tests always run.

**End-to-end (Playwright)** — drives the real web UI in headless Chromium against the dev server on a fresh temporary data folder; no LLM key needed (uses library answers, the calculator tool, upload/ingestion, admin pages, metrics and share links):

```bash
uv run playwright install chromium      # once
uv run pytest tests_e2e -q
```

CI (`.github/workflows/ci-cd.yaml`) runs three jobs: `tests` (the unit/API suite above against a PostgreSQL service), `e2e` (Playwright against the dev server) and `docker` (builds the image and smoke-checks that it imports the app).

## Evaluating answers (RAGAS)

The tests check that the code works; the evaluation checks how *good* the answers are. [RAGAS](https://docs.ragas.io) scores each answer from 0 to 1, using an LLM as the judge:

| Metric | Question it answers |
|---|---|
| `faithfulness` | Does the answer stick to the retrieved chunks, or does it make things up? |
| `answer_relevancy` | Does the answer address the question? |
| `context_precision` | Were the retrieved chunks relevant, with the useful ones first? |
| `context_recall` | Did retrieval find everything the reference answer needs? |
| `source_hit` | Share of the question's expected `sources` (PDF names) found among the retrieved chunks. No LLM: a plain file-name check. |

The table also flags answers that are bare refusals ("I don't know based on the provided documents"), the failure mode the prompt is meant to avoid. A marked "General knowledge, not from your documents" answer is not a refusal.

`eval/testset.json` holds questions about the 2026 cholesterol guideline and the documents in `test_docs/eval-corpus/` (statin labels, WHO and CDC hypertension guidance, DASH, two ML papers), each with a reference answer and, for the corpus questions, the `sources` that contain it. Some questions need two documents or must pick the right one among similar ones (Crestor vs. Lipitor). There are also off-topic questions (no reference) that should be answered in `general` mode.

The judge is a local model behind any OpenAI-compatible server, by default Qwen4 on llama.cpp:

1. Start the backend with the guideline and the eval corpus uploaded (`docker compose up -d`, then `uv run python -m scripts.bulk_upload test_docs/eval-corpus`).
2. Start the judge: `llama-server ... --jinja --port 8081`.
3. Run:

```bash
uv run python -m eval.run_eval                  # all questions
uv run python -m eval.run_eval --limit 2        # quick check
uv run python -m eval.run_eval --label rerank   # name the run
```

`HYBRID_ENABLED=false` turns off the BM25 half the same way (it only applies when the reranker is on). To compare with and without the reranker on the same code and documents, switch it off with `RERANK_ENABLED=false` (then retrieval is plain vector search with the old 0.60 distance cutoff). `/health` shows which mode is on, and the result file records it:

```powershell
$env:RERANK_ENABLED = "false"; docker compose up -d   # baseline
uv run python -m eval.run_eval --label baseline
$env:RERANK_ENABLED = "true"; docker compose up -d    # reranker on
uv run python -m eval.run_eval --label rerank
```

Answers come from the real app (Gemini, cache bypassed with `use_cache: false`). Results print as a table and are saved to `eval/results/<date>_<label>.json`, so a change such as reranking can be compared with the baseline. Scores come from an LLM judge: compare runs with each other rather than reading them as absolute truth.

## Bulk upload

Upload every supported file in a folder (backend must be running):

```bash
uv run python -m scripts.bulk_upload test_docs/eval-corpus
uv run python -m scripts.bulk_upload my_docs/ --recursive --backend http://127.0.0.1:8000
```

Files whose text matches a document that is already uploaded are skipped (the backend returns `409`), so running it twice on the same folder is safe.
