# backend/store.py - sessions, messages, traces and feedback in one SQLite file
"""
Python's built-in sqlite3, no extra service. One file (data/rag.db by default,
RAG_DB_PATH to change it) holds:

  sessions  one conversation: id, title, agent, timestamps
  messages  user and assistant turns, each assistant turn linked to its trace
  traces    one per /chat call: input, output, status, total time, metadata
  spans     the steps inside a trace (route, retrieve, rerank, llm, ...), nested
  feedback  thumbs up/down (+ comment) on an answer, keyed by trace
"""
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from backend import privacy
from backend.pg_store import PostgresConnection, pg_schema

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT, agent TEXT,
    user_id TEXT, workspace_id TEXT NOT NULL DEFAULT 'default',
    created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, trace_id TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY, session_id TEXT, name TEXT, input TEXT, output TEXT,
    status TEXT, error TEXT, started_at REAL, duration_ms REAL, meta TEXT,
    user_id TEXT, workspace_id TEXT NOT NULL DEFAULT 'default'
);
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
    parent_id INTEGER, name TEXT, started_at REAL, duration_ms REAL,
    input TEXT, output TEXT, status TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL, rating INTEGER NOT NULL, comment TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    is_platform_admin INTEGER NOT NULL DEFAULT 0,
    disabled INTEGER NOT NULL DEFAULT 0,
    created_at REAL,
    last_login_at REAL
);
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    owner_id TEXT,
    created_at REAL,
    daily_request_quota INTEGER,
    daily_cost_budget_usd REAL
);
CREATE TABLE IF NOT EXISTS memberships (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL DEFAULT 'viewer',
    created_at REAL,
    PRIMARY KEY (workspace_id, user_id)
);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL,
    expires_at REAL
);
CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, user_id TEXT, workspace_id TEXT, endpoint TEXT, model TEXT, provider TEXT,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0, latency_ms REAL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, user_id TEXT, actor TEXT, workspace_id TEXT,
    action TEXT, target TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS rate_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT, bucket TEXT, ts REAL
);
CREATE TABLE IF NOT EXISTS session_shares (
    token TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_by TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS ingest_jobs (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT,
    filename TEXT, file_type TEXT, original_path TEXT,
    chunk_size INTEGER DEFAULT 1000, chunk_overlap INTEGER DEFAULT 200,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT DEFAULT '',
    progress REAL NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT,
    options TEXT,
    result TEXT,
    created_at REAL, started_at REAL, finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces(session_id, started_at);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id, id);
CREATE INDEX IF NOT EXISTS idx_memberships_user ON memberships(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(ts);
CREATE INDEX IF NOT EXISTS idx_usage_user_ts ON usage_events(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_usage_workspace_ts ON usage_events(workspace_id, ts);
CREATE TABLE IF NOT EXISTS connectors (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT,
    name TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'url',
    url TEXT NOT NULL,
    max_pages INTEGER NOT NULL DEFAULT 10,
    same_domain INTEGER NOT NULL DEFAULT 1,
    schedule_minutes INTEGER NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL DEFAULT 'workspace',
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'idle',
    last_error TEXT,
    last_sync_at REAL,
    next_sync_at REAL,
    last_summary TEXT,
    created_at REAL, updated_at REAL
);
CREATE TABLE IF NOT EXISTS connector_pages (
    connector_id TEXT NOT NULL REFERENCES connectors(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    document_id TEXT,
    content_hash TEXT,
    title TEXT,
    first_seen REAL,
    last_seen REAL,
    PRIMARY KEY (connector_id, url)
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
CREATE INDEX IF NOT EXISTS idx_rate_events_key ON rate_events(key, bucket, ts);
CREATE INDEX IF NOT EXISTS idx_ingest_jobs_status ON ingest_jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_ingest_jobs_document ON ingest_jobs(document_id);
CREATE INDEX IF NOT EXISTS idx_connectors_due ON connectors(enabled, next_sync_at);
"""


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _load(text):
    return json.loads(text) if text else None


class Store:
    def __init__(self, path: str, database_url: str | None = None):
        """SQLite file by default; PostgreSQL when DATABASE_URL (or database_url)
        is a postgres:// / postgresql:// DSN. The same methods and schema work
        on both backends."""
        dsn = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
        self.backend = "postgres" if dsn.lower().startswith(("postgres://", "postgresql://")) else "sqlite"
        self._lock = threading.Lock()
        if self.backend == "postgres":
            self.path = None
            self._db = PostgresConnection(dsn)
            with self._lock:
                self._db.executescript(pg_schema(SCHEMA))
                self._db.commit()
            return
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Additive migrations for databases created by older versions."""
        if self.backend == "postgres":
            return          # schema above is always created with the current columns
        for table in ("sessions", "traces"):
            cols = {row["name"] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if "user_id" not in cols:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN user_id TEXT")
            if "workspace_id" not in cols:
                self._db.execute(
                    f"ALTER TABLE {table} ADD COLUMN workspace_id TEXT NOT NULL DEFAULT 'default'")
        workspace_cols = {row["name"] for row in self._db.execute("PRAGMA table_info(workspaces)")}
        if "daily_request_quota" not in workspace_cols:
            self._db.execute("ALTER TABLE workspaces ADD COLUMN daily_request_quota INTEGER")
        if "daily_cost_budget_usd" not in workspace_cols:
            self._db.execute("ALTER TABLE workspaces ADD COLUMN daily_cost_budget_usd REAL")
        self._db.commit()

    def _run(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._db.execute(sql, params)
            rows = cur.fetchall()
            self._db.commit()
            return rows

    def close(self):
        with self._lock:
            self._db.close()

    # ---------- sessions ----------
    def ensure_session(self, session_id: str | None, title: str = "", agent: str = "",
                       user_id: str | None = None, workspace_id: str = "default") -> str:
        session_id = session_id or uuid.uuid4().hex
        now = time.time()
        self._run("INSERT OR IGNORE INTO sessions (id, title, agent, user_id, workspace_id, "
                  "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (session_id, title[:80], agent, user_id, workspace_id, now, now))
        return session_id

    def get_session_owner(self, session_id: str) -> dict | None:
        """Ownership of a session (who created it, which workspace), or None."""
        rows = self._run("SELECT id, user_id, workspace_id FROM sessions WHERE id = ?", (session_id,))
        return dict(rows[0]) if rows else None

    def touch_session(self, session_id: str, agent: str = ""):
        self._run("UPDATE sessions SET updated_at = ?, agent = COALESCE(NULLIF(?, ''), agent) WHERE id = ?",
                  (time.time(), agent, session_id))

    def list_sessions(self, limit: int = 100, offset: int = 0, search: str = "",
                      workspace_id: str | None = None, user_id: str | None = None) -> list[dict]:
        sql = """SELECT s.*, COUNT(m.id) AS messages
                 FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
                 WHERE """
        params: list = []
        filters = ["(s.title LIKE ? OR s.id LIKE ?)"]
        params += [f"%{search}%", f"{search}%"]
        if workspace_id:
            filters.append("s.workspace_id = ?")
            params.append(workspace_id)
        if user_id:
            filters.append("s.user_id = ?")
            params.append(user_id)
        sql += " AND ".join(filters)
        sql += " GROUP BY s.id ORDER BY s.updated_at DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        return [dict(r) for r in self._run(sql, params)]

    def rename_session(self, session_id: str, title: str) -> bool:
        rows = self._run("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ? RETURNING id",
                         (title[:80], time.time(), session_id))
        return bool(rows)

    def delete_last_exchange(self, session_id: str) -> int:
        """Delete the newest assistant message and the user message before it
        (used by regenerate/edit: the next answer replaces the last exchange)."""
        rows = self._run("SELECT id, role FROM messages WHERE session_id = ? ORDER BY id DESC",
                         (session_id,))
        for index, row in enumerate(rows):
            if row["role"] != "assistant":
                continue
            ids = [row["id"]]
            if index + 1 < len(rows) and rows[index + 1]["role"] == "user":
                ids.append(rows[index + 1]["id"])
            marks = ",".join("?" * len(ids))
            self._run(f"DELETE FROM messages WHERE id IN ({marks})", ids)
            return len(ids)
        return 0

    # ---------- read-only share links ----------
    def get_session_share(self, session_id: str) -> dict | None:
        rows = self._run("SELECT * FROM session_shares WHERE session_id = ? ORDER BY created_at LIMIT 1",
                         (session_id,))
        return dict(rows[0]) if rows else None

    def create_session_share(self, token: str, session_id: str, created_by: str | None) -> dict:
        self._run("INSERT OR REPLACE INTO session_shares (token, session_id, created_by, created_at) "
                  "VALUES (?, ?, ?, ?)", (token, session_id, created_by, time.time()))
        return self.get_session_share(session_id)

    def delete_session_share(self, session_id: str) -> bool:
        rows = self._run("DELETE FROM session_shares WHERE session_id = ? RETURNING token", (session_id,))
        return bool(rows)

    def get_shared_session(self, token: str) -> dict | None:
        rows = self._run("SELECT session_id FROM session_shares WHERE token = ?", (token,))
        return self.get_session(rows[0]["session_id"]) if rows else None

    def get_session(self, session_id: str) -> dict | None:
        rows = self._run("SELECT * FROM sessions WHERE id = ?", (session_id,))
        if not rows:
            return None
        session = dict(rows[0])
        messages = [dict(r) for r in self._run(
            "SELECT role, content, trace_id, created_at FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,))]
        # Assistant messages replay the answer metadata (mode, sources, agent,
        # cached, stopped) from their trace so the chat UI can re-render a
        # reloaded conversation exactly like a live one.
        for message in messages:
            if message["role"] != "assistant":
                continue
            trace = self.get_trace(message["trace_id"]) if message.get("trace_id") else None
            out = (trace or {}).get("output") or {}
            message["mode"] = out.get("mode") or "general"
            message["agent"] = out.get("agent") or "general"
            message["cached"] = bool(out.get("cached"))
            message["stopped"] = bool(out.get("stopped"))
            message["sources"] = out.get("sources") or []
        session["messages"] = messages
        return session

    def delete_session(self, session_id: str) -> bool:
        trace_ids = [r["id"] for r in self._run("SELECT id FROM traces WHERE session_id = ?", (session_id,))]
        for tid in trace_ids:
            self._run("DELETE FROM feedback WHERE trace_id = ?", (tid,))
        self._run("DELETE FROM traces WHERE session_id = ?", (session_id,))
        return bool(self._run("DELETE FROM sessions WHERE id = ? RETURNING id", (session_id,)))

    def prune_empty_sessions(self) -> int:
        """Delete sessions that never got a message or a trace (e.g. a restart mid-request)."""
        rows = self._run(
            "DELETE FROM sessions WHERE NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = sessions.id) "
            "AND NOT EXISTS (SELECT 1 FROM traces t WHERE t.session_id = sessions.id) RETURNING id")
        return len(rows)

    # ---------- messages ----------
    def add_message(self, session_id: str, role: str, content: str, trace_id: str | None = None):
        self._run("INSERT INTO messages (session_id, role, content, trace_id, created_at) VALUES (?, ?, ?, ?, ?)",
                  (session_id, role, content, trace_id, time.time()))

    def history(self, session_id: str, turns: int = 6) -> list[dict]:
        """The last `turns` user/assistant pairs, oldest first: [{"user", "bot"}]."""
        rows = self._run("SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                         (session_id, turns * 2))
        pairs, bot = [], None
        for r in rows:                      # newest first
            if r["role"] == "assistant":
                bot = r["content"]
            elif bot is not None:
                pairs.append({"user": r["content"], "bot": bot})
                bot = None
        return pairs[::-1]

    # ---------- traces ----------
    def save_trace(self, trace: dict, spans: list[dict],
                   workspace_id: str = "default", user_id: str | None = None):
        if privacy.enabled():
            # PII/secrets never reach the stored trace (the live answer is untouched).
            trace = {
                **trace,
                "input": privacy.redact_obj(trace.get("input")),
                "output": privacy.redact_obj(trace.get("output")),
                "meta": privacy.redact_obj(trace.get("meta")),
                "error": privacy.redact(str(trace["error"])) if trace.get("error") else None,
            }
            spans = [{
                **s,
                "input": privacy.redact_obj(s.get("input")),
                "output": privacy.redact_obj(s.get("output")),
                "error": privacy.redact(str(s["error"])) if s.get("error") else None,
            } for s in spans]
        self._run("""INSERT OR REPLACE INTO traces
            (id, session_id, name, input, output, status, error, started_at, duration_ms, meta,
             user_id, workspace_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (trace["id"], trace.get("session_id"), trace["name"], _dump(trace.get("input")),
             _dump(trace.get("output")), trace["status"], trace.get("error"),
             trace["started_at"], trace["duration_ms"], _dump(trace.get("meta")),
             user_id, workspace_id))
        ids = {}
        for s in spans:                     # parents always come before children
            rows = self._run("""INSERT INTO spans
                (trace_id, parent_id, name, started_at, duration_ms, input, output, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                (trace["id"], ids.get(s.get("parent")), s["name"], s["started_at"], s["duration_ms"],
                 _dump(s.get("input")), _dump(s.get("output")), s["status"], s.get("error")))
            ids[s["key"]] = rows[0]["id"]

    def list_traces(self, limit: int = 100, offset: int = 0, session_id: str | None = None,
                    status: str | None = None, workspace_id: str | None = None) -> list[dict]:
        where, params = [], []
        if session_id:
            where.append("t.session_id = ?"); params.append(session_id)
        if status:
            where.append("t.status = ?"); params.append(status)
        if workspace_id:
            where.append("t.workspace_id = ?"); params.append(workspace_id)
        sql = ("SELECT t.id, t.session_id, t.name, t.input, t.output, t.status, t.started_at, t.duration_ms, "
               "t.meta, t.user_id, t.workspace_id, "
               "(SELECT rating FROM feedback f WHERE f.trace_id = t.id ORDER BY f.id DESC LIMIT 1) AS rating "
               "FROM traces t" + (" WHERE " + " AND ".join(where) if where else "") +
               " ORDER BY t.started_at DESC LIMIT ? OFFSET ?")
        out = []
        for r in self._run(sql, (*params, limit, offset)):
            d = dict(r)
            d["input"], d["output"], d["meta"] = _load(d["input"]), _load(d["output"]), _load(d["meta"])
            out.append(d)
        return out

    def get_trace(self, trace_id: str) -> dict | None:
        rows = self._run("SELECT * FROM traces WHERE id = ?", (trace_id,))
        if not rows:
            return None
        t = dict(rows[0])
        for k in ("input", "output", "meta"):
            t[k] = _load(t[k])
        t["spans"] = []
        for r in self._run("SELECT * FROM spans WHERE trace_id = ? ORDER BY id", (trace_id,)):
            s = dict(r)
            s["input"], s["output"] = _load(s["input"]), _load(s["output"])
            t["spans"].append(s)
        t["feedback"] = [dict(r) for r in self._run(
            "SELECT rating, comment, created_at FROM feedback WHERE trace_id = ? ORDER BY id", (trace_id,))]
        return t

    # ---------- feedback ----------
    def add_feedback(self, trace_id: str, rating: int, comment: str = "") -> bool:
        if not self._run("SELECT 1 FROM traces WHERE id = ?", (trace_id,)):
            return False
        self._run("INSERT INTO feedback (trace_id, rating, comment, created_at) VALUES (?, ?, ?, ?)",
                  (trace_id, rating, comment[:1000], time.time()))
        return True

    # ---------- users, workspaces, memberships, auth sessions (Phase 0) ----------
    DEFAULT_WORKSPACE = "default"

    def count_users(self) -> int:
        return self._run("SELECT COUNT(*) AS n FROM users")[0]["n"]

    def ensure_default_workspace(self) -> str:
        self._run("INSERT OR IGNORE INTO workspaces (id, name, owner_id, created_at) VALUES (?, ?, NULL, ?)",
                  (self.DEFAULT_WORKSPACE, "Default workspace", time.time()))
        return self.DEFAULT_WORKSPACE

    def create_user(self, email: str, name: str, password_hash: str,
                    is_platform_admin: bool = False) -> dict | None:
        user_id = uuid.uuid4().hex
        try:
            self._run("INSERT INTO users (id, email, name, password_hash, is_platform_admin, disabled, created_at) "
                      "VALUES (?, ?, ?, ?, ?, 0, ?)",
                      (user_id, email, name, password_hash, int(bool(is_platform_admin)), time.time()))
        except sqlite3.IntegrityError:
            return None
        return self.get_user(user_id)

    def get_user(self, user_id: str) -> dict | None:
        rows = self._run("SELECT * FROM users WHERE id = ?", (user_id,))
        return dict(rows[0]) if rows else None

    def get_user_by_email(self, email: str) -> dict | None:
        rows = self._run("SELECT * FROM users WHERE email = ?", (email,))
        return dict(rows[0]) if rows else None

    def list_users(self) -> list[dict]:
        return [dict(r) for r in self._run(
            "SELECT id, email, name, is_platform_admin, disabled, created_at, last_login_at "
            "FROM users ORDER BY created_at")]

    def update_user(self, user_id: str, **fields) -> dict | None:
        allowed = {"name", "is_platform_admin", "disabled", "password_hash"}
        sets, params = [], []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"cannot update user field {key!r}")
            sets.append(f"{key} = ?")
            params.append(int(value) if key in ("is_platform_admin", "disabled") else value)
        if sets:
            params.append(user_id)
            self._run(f"UPDATE users SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_user(user_id)

    def touch_login(self, user_id: str) -> None:
        self._run("UPDATE users SET last_login_at = ? WHERE id = ?", (time.time(), user_id))

    def count_platform_admins(self) -> int:
        return self._run("SELECT COUNT(*) AS n FROM users WHERE is_platform_admin = 1 AND disabled = 0")[0]["n"]

    def create_workspace(self, name: str, owner_id: str | None = None) -> dict:
        workspace_id = uuid.uuid4().hex
        self._run("INSERT INTO workspaces (id, name, owner_id, created_at) VALUES (?, ?, ?, ?)",
                  (workspace_id, name, owner_id, time.time()))
        if owner_id:
            self.add_member(workspace_id, owner_id, "owner")
        return self.get_workspace(workspace_id)

    def get_workspace(self, workspace_id: str) -> dict | None:
        rows = self._run("SELECT * FROM workspaces WHERE id = ?", (workspace_id,))
        return dict(rows[0]) if rows else None

    def list_workspaces(self) -> list[dict]:
        return [dict(r) for r in self._run("SELECT * FROM workspaces ORDER BY created_at, name")]

    def list_user_workspaces(self, user_id: str) -> list[dict]:
        return [dict(r) for r in self._run(
            "SELECT w.id, w.name, w.owner_id, w.created_at, m.role FROM memberships m "
            "JOIN workspaces w ON w.id = m.workspace_id WHERE m.user_id = ? ORDER BY w.created_at, w.name",
            (user_id,))]

    def get_membership(self, workspace_id: str, user_id: str) -> dict | None:
        rows = self._run("SELECT * FROM memberships WHERE workspace_id = ? AND user_id = ?",
                         (workspace_id, user_id))
        return dict(rows[0]) if rows else None

    def add_member(self, workspace_id: str, user_id: str, role: str = "viewer") -> None:
        self._run("INSERT INTO memberships (workspace_id, user_id, role, created_at) VALUES (?, ?, ?, ?) "
                  "ON CONFLICT(workspace_id, user_id) DO UPDATE SET role = excluded.role",
                  (workspace_id, user_id, role, time.time()))

    def remove_member(self, workspace_id: str, user_id: str) -> bool:
        rows = self._run("DELETE FROM memberships WHERE workspace_id = ? AND user_id = ? RETURNING user_id",
                         (workspace_id, user_id))
        return bool(rows)

    def list_members(self, workspace_id: str) -> list[dict]:
        return [dict(r) for r in self._run(
            "SELECT m.user_id, m.role, m.created_at, u.email, u.name, u.disabled, u.is_platform_admin "
            "FROM memberships m JOIN users u ON u.id = m.user_id WHERE m.workspace_id = ? ORDER BY u.email",
            (workspace_id,))]

    def count_workspace_owners(self, workspace_id: str) -> int:
        return self._run("SELECT COUNT(*) AS n FROM memberships WHERE workspace_id = ? AND role = 'owner'",
                         (workspace_id,))[0]["n"]

    def create_auth_session(self, token_hash: str, user_id: str, expires_at: float) -> None:
        self._run("INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                  (token_hash, user_id, time.time(), expires_at))

    def get_auth_session(self, token_hash: str) -> dict | None:
        rows = self._run("SELECT * FROM auth_sessions WHERE token_hash = ?", (token_hash,))
        return dict(rows[0]) if rows else None

    def delete_auth_session(self, token_hash: str) -> None:
        self._run("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))

    def delete_user_sessions(self, user_id: str) -> None:
        self._run("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))

    def prune_auth_sessions(self, now: float | None = None) -> int:
        rows = self._run("DELETE FROM auth_sessions WHERE expires_at < ? RETURNING token_hash",
                         (now if now is not None else time.time(),))
        return len(rows)

    # ---------- usage, cost, audit, rate limits, retention (Phase 0 · PR 3) ----------
    def update_workspace_limits(self, workspace_id: str, daily_request_quota=None,
                                daily_cost_budget_usd=None) -> dict | None:
        self._run("UPDATE workspaces SET daily_request_quota = ?, daily_cost_budget_usd = ? WHERE id = ?",
                  (daily_request_quota, daily_cost_budget_usd, workspace_id))
        return self.get_workspace(workspace_id)

    def add_usage(self, user_id, workspace_id, endpoint, model, provider,
                  input_tokens, output_tokens, cost_usd, latency_ms) -> None:
        self._run("INSERT INTO usage_events (ts, user_id, workspace_id, endpoint, model, provider, "
                  "input_tokens, output_tokens, cost_usd, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (time.time(), user_id, workspace_id, endpoint, model or "", provider or "",
                   int(input_tokens or 0), int(output_tokens or 0), float(cost_usd or 0), float(latency_ms or 0)))

    def count_user_requests(self, user_id: str, since: float) -> int:
        return self._run("SELECT COUNT(*) AS n FROM usage_events WHERE user_id = ? "
                         "AND endpoint = 'chat' AND ts >= ?", (user_id, since))[0]["n"]

    def workspace_cost_since(self, workspace_id: str, since: float) -> float:
        row = self._run("SELECT COALESCE(SUM(cost_usd), 0) AS c FROM usage_events "
                        "WHERE workspace_id = ? AND ts >= ?", (workspace_id, since))[0]
        return float(row["c"] or 0)

    def usage_totals(self, since: float, workspace_id: str | None = None) -> dict:
        sql = ("SELECT COUNT(*) AS requests, COALESCE(SUM(input_tokens), 0) AS input_tokens, "
               "COALESCE(SUM(output_tokens), 0) AS output_tokens, COALESCE(SUM(cost_usd), 0) AS cost_usd "
               "FROM usage_events WHERE ts >= ?")
        params: list = [since]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        row = dict(self._run(sql, params)[0])
        row["cost_usd"] = round(float(row["cost_usd"]), 6)
        return row

    def usage_by_user(self, since: float, workspace_id: str | None = None) -> list[dict]:
        sql = ("SELECT e.user_id AS user_id, "
               "COALESCE(u.email, CASE WHEN e.user_id IS NULL THEN 'admin-key' ELSE e.user_id END) AS email, "
               "COUNT(*) AS requests, COALESCE(SUM(e.input_tokens), 0) AS input_tokens, "
               "COALESCE(SUM(e.output_tokens), 0) AS output_tokens, COALESCE(SUM(e.cost_usd), 0) AS cost_usd "
               "FROM usage_events e LEFT JOIN users u ON u.id = e.user_id WHERE e.ts >= ?")
        params: list = [since]
        if workspace_id:
            sql += " AND e.workspace_id = ?"
            params.append(workspace_id)
        sql += " GROUP BY e.user_id, u.email ORDER BY cost_usd DESC, requests DESC"
        rows = [dict(r) for r in self._run(sql, params)]
        for row in rows:
            row["cost_usd"] = round(float(row["cost_usd"]), 6)
        return rows

    def usage_by_model(self, since: float, workspace_id: str | None = None) -> list[dict]:
        sql = ("SELECT model, provider, COUNT(*) AS requests, "
               "COALESCE(SUM(input_tokens), 0) AS input_tokens, COALESCE(SUM(output_tokens), 0) AS output_tokens, "
               "COALESCE(SUM(cost_usd), 0) AS cost_usd FROM usage_events WHERE ts >= ?")
        params: list = [since]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        sql += " GROUP BY model, provider ORDER BY cost_usd DESC"
        rows = [dict(r) for r in self._run(sql, params)]
        for row in rows:
            row["cost_usd"] = round(float(row["cost_usd"]), 6)
        return rows

    def usage_by_day(self, since: float, workspace_id: str | None = None) -> list[dict]:
        sql = ("SELECT date(ts, 'unixepoch') AS day, COUNT(*) AS requests, "
               "COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens, "
               "COALESCE(SUM(cost_usd), 0) AS cost_usd FROM usage_events WHERE ts >= ?")
        params: list = [since]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        sql += " GROUP BY day ORDER BY day DESC"
        rows = [dict(r) for r in self._run(sql, params)]
        for row in rows:
            row["cost_usd"] = round(float(row["cost_usd"]), 6)
        return rows

    def add_audit(self, user_id, actor, workspace_id, action, target: str = "", detail=None) -> None:
        self._run("INSERT INTO audit_log (ts, user_id, actor, workspace_id, action, target, detail) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (time.time(), user_id, actor, workspace_id, action, target or "",
                   _dump(detail) if detail is not None else None))

    def list_audit(self, limit: int = 100, offset: int = 0, workspace_id: str | None = None,
                   action: str | None = None, search: str = "") -> list[dict]:
        where, params = [], []
        if workspace_id:
            where.append("workspace_id = ?"); params.append(workspace_id)
        if action:
            where.append("action = ?"); params.append(action)
        if search:
            where.append("(actor LIKE ? OR target LIKE ? OR action LIKE ?)")
            params += [f"%{search}%"] * 3
        sql = "SELECT * FROM audit_log" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        out = []
        for row in self._run(sql, (*params, limit, offset)):
            entry = dict(row)
            entry["detail"] = _load(entry.get("detail"))
            out.append(entry)
        return out

    def audit_actions(self) -> list[str]:
        return [r["action"] for r in self._run("SELECT DISTINCT action FROM audit_log ORDER BY action")]

    def add_rate_event(self, key: str, bucket: str, ts: float) -> None:
        self._run("INSERT INTO rate_events (key, bucket, ts) VALUES (?, ?, ?)", (key, bucket, ts))

    def count_rate_events(self, key: str, bucket: str, since: float) -> int:
        return self._run("SELECT COUNT(*) AS n FROM rate_events WHERE key = ? AND bucket = ? AND ts > ?",
                         (key, bucket, since))[0]["n"]

    def oldest_rate_event(self, key: str, bucket: str, since: float) -> float | None:
        row = self._run("SELECT MIN(ts) AS t FROM rate_events WHERE key = ? AND bucket = ? AND ts > ?",
                        (key, bucket, since))[0]
        return row["t"] if row and row["t"] is not None else None

    def prune_rate_events(self, before: float) -> int:
        return len(self._run("DELETE FROM rate_events WHERE ts < ? RETURNING id", (before,)))

    def prune_old_data(self, trace_cutoff: float | None = None, audit_cutoff: float | None = None,
                       usage_cutoff: float | None = None) -> dict:
        """Delete data older than the cutoffs. Returns how many rows were removed."""
        out = {"traces": 0, "feedback": 0, "audit": 0, "usage": 0}
        if trace_cutoff is not None:
            ids = [r["id"] for r in self._run("SELECT id FROM traces WHERE started_at < ?", (trace_cutoff,))]
            if ids:
                marks = ",".join("?" * len(ids))
                fb = self._run(f"DELETE FROM feedback WHERE trace_id IN ({marks}) RETURNING id", ids)
                tr = self._run("DELETE FROM traces WHERE started_at < ? RETURNING id", (trace_cutoff,))
                out["feedback"], out["traces"] = len(fb), len(tr)
                self._run("DELETE FROM spans WHERE trace_id NOT IN (SELECT id FROM traces)")
        if audit_cutoff is not None:
            out["audit"] = len(self._run("DELETE FROM audit_log WHERE ts < ? RETURNING id", (audit_cutoff,)))
        if usage_cutoff is not None:
            out["usage"] = len(self._run("DELETE FROM usage_events WHERE ts < ? RETURNING id", (usage_cutoff,)))
        return out

    # ---------- ingestion jobs (Phase 1 · PR 1) ----------
    INGEST_ACTIVE = ("queued", "processing")
    INGEST_DONE = ("ready", "failed", "cancelled")

    @staticmethod
    def _job_dict(row) -> dict:
        d = dict(row)
        d["result"] = _load(d.get("result"))
        d["options"] = _load(d.get("options")) or {}
        return d

    def create_ingest_job(self, job_id: str, document_id: str, workspace_id: str, user_id,
                          filename: str, file_type: str, original_path: str, content_hash: str,
                          chunk_size: int = 1000, chunk_overlap: int = 200, options: dict | None = None) -> dict:
        self._run("INSERT INTO ingest_jobs (id, document_id, workspace_id, user_id, filename, file_type, "
                  "original_path, chunk_size, chunk_overlap, status, stage, progress, attempts, "
                  "cancel_requested, content_hash, options, created_at) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (job_id, document_id, workspace_id, user_id, filename, file_type, original_path,
                   int(chunk_size), int(chunk_overlap), "queued", "queued", 0, 0, 0, content_hash,
                   _dump(options or {}), time.time()))
        return self.get_ingest_job(job_id)

    def get_ingest_job(self, job_id: str) -> dict | None:
        rows = self._run("SELECT * FROM ingest_jobs WHERE id = ?", (job_id,))
        return self._job_dict(rows[0]) if rows else None

    def list_ingest_jobs(self, status: str | None = None, workspace_id: str | None = None,
                         document_id: str | None = None, active_only: bool = False,
                         limit: int = 100) -> list[dict]:
        where, params = [], []
        if active_only:
            where.append("status IN ('queued', 'processing')")
        elif status:
            where.append("status = ?"); params.append(status)
        if workspace_id:
            where.append("workspace_id = ?"); params.append(workspace_id)
        if document_id:
            where.append("document_id = ?"); params.append(document_id)
        sql = "SELECT * FROM ingest_jobs" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY created_at DESC LIMIT ?"
        return [self._job_dict(r) for r in self._run(sql, (*params, limit))]

    def claim_next_ingest_job(self) -> dict | None:
        """Atomically move the oldest queued job to processing and return it."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM ingest_jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1").fetchall()
            if not rows:
                return None
            job = self._job_dict(rows[0])
            self._db.execute("UPDATE ingest_jobs SET status = 'processing', started_at = ?, "
                             "attempts = attempts + 1, stage = 'starting', progress = 1 WHERE id = ?",
                             (time.time(), job["id"]))
            self._db.commit()
            job["status"], job["stage"], job["progress"] = "processing", "starting", 1
            job["attempts"] = int(job.get("attempts") or 0) + 1
            return job

    def update_ingest_job(self, job_id: str, **fields) -> dict | None:
        allowed = {"status", "stage", "progress", "error", "cancel_requested", "result",
                   "started_at", "finished_at", "attempts"}
        sets, params = [], []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"cannot update ingest job field {key!r}")
            sets.append(f"{key} = ?")
            if key == "result" and isinstance(value, (dict, list)):
                value = _dump(value)
            params.append(int(value) if key == "cancel_requested" else value)
        if sets:
            params.append(job_id)
            self._run(f"UPDATE ingest_jobs SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_ingest_job(job_id)

    def requeue_stuck_ingest_jobs(self) -> int:
        rows = self._run("UPDATE ingest_jobs SET status = 'queued', stage = 'queued', progress = 0, "
                         "error = NULL WHERE status = 'processing' RETURNING id")
        return len(rows)

    def retry_ingest_job(self, job_id: str) -> dict | None:
        self._run("UPDATE ingest_jobs SET status = 'queued', stage = 'queued', progress = 0, error = NULL, "
                  "result = NULL, cancel_requested = 0, started_at = NULL, finished_at = NULL WHERE id = ?",
                  (job_id,))
        return self.get_ingest_job(job_id)

    def cancel_ingest_job(self, job_id: str) -> dict | None:
        """Cancel a queued job right away; ask the worker to stop a running one."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM ingest_jobs WHERE id = ?", (job_id,)).fetchall()
            if not rows:
                return None
            job = self._job_dict(rows[0])
            if job["status"] == "queued":
                self._db.execute("UPDATE ingest_jobs SET status = 'cancelled', stage = 'cancelled', "
                                 "cancel_requested = 1, finished_at = ? WHERE id = ?", (time.time(), job_id))
            elif job["status"] == "processing":
                self._db.execute("UPDATE ingest_jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
            self._db.commit()
        return self.get_ingest_job(job_id)

    def delete_ingest_jobs_for_document(self, document_id: str) -> int:
        rows = self._run("DELETE FROM ingest_jobs WHERE document_id = ? RETURNING id", (document_id,))
        return len(rows)

    def ingest_queue_counts(self) -> dict:
        out = {"queued": 0, "processing": 0}
        for row in self._run("SELECT status, COUNT(*) AS n FROM ingest_jobs "
                             "WHERE status IN ('queued', 'processing') GROUP BY status"):
            out[row["status"]] = row["n"]
        return out

    # ---------- connectors (Phase 1 · PR 2) ----------
    @staticmethod
    def _connector_dict(row) -> dict:
        d = dict(row)
        d["last_summary"] = _load(d.get("last_summary"))
        return d

    def create_connector(self, connector_id: str, workspace_id: str, user_id, name: str, url: str,
                         max_pages: int = 10, same_domain: bool = True, schedule_minutes: int = 0,
                         visibility: str = "workspace") -> dict:
        now = time.time()
        self._run("INSERT INTO connectors (id, workspace_id, user_id, name, type, url, max_pages, "
                  "same_domain, schedule_minutes, visibility, enabled, status, created_at, updated_at) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (connector_id, workspace_id, user_id, name, "url", url, int(max_pages),
                   int(bool(same_domain)), int(schedule_minutes), visibility, 1, "idle", now, now))
        return self.get_connector(connector_id)

    def get_connector(self, connector_id: str) -> dict | None:
        rows = self._run("SELECT * FROM connectors WHERE id = ?", (connector_id,))
        return self._connector_dict(rows[0]) if rows else None

    def list_connectors(self, workspace_id: str | None = None) -> list[dict]:
        if workspace_id:
            rows = self._run("SELECT * FROM connectors WHERE workspace_id = ? ORDER BY created_at DESC",
                             (workspace_id,))
        else:
            rows = self._run("SELECT * FROM connectors ORDER BY created_at DESC")
        return [self._connector_dict(r) for r in rows]

    def update_connector(self, connector_id: str, **fields) -> dict | None:
        allowed = {"name", "url", "max_pages", "same_domain", "schedule_minutes", "visibility",
                   "enabled", "status", "last_error", "last_sync_at", "next_sync_at", "last_summary"}
        sets, params = [], []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"cannot update connector field {key!r}")
            sets.append(f"{key} = ?")
            if key == "last_summary" and isinstance(value, (dict, list)):
                value = _dump(value)
            elif key in ("same_domain", "enabled"):
                value = int(bool(value))
            params.append(value)
        if sets:
            sets.append("updated_at = ?")
            params.append(time.time())
            params.append(connector_id)
            self._run(f"UPDATE connectors SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_connector(connector_id)

    def delete_connector(self, connector_id: str) -> bool:
        self._run("DELETE FROM connector_pages WHERE connector_id = ?", (connector_id,))
        rows = self._run("DELETE FROM connectors WHERE id = ? RETURNING id", (connector_id,))
        return bool(rows)

    def due_connectors(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        rows = self._run(
            "SELECT * FROM connectors WHERE enabled = 1 AND status IN ('idle', 'error', 'queued') "
            "AND (status = 'queued' OR (schedule_minutes > 0 AND (next_sync_at IS NULL OR next_sync_at <= ?))) "
            "ORDER BY created_at", (now,))
        return [self._connector_dict(r) for r in rows]

    def list_connector_pages(self, connector_id: str) -> list[dict]:
        return [dict(r) for r in self._run(
            "SELECT * FROM connector_pages WHERE connector_id = ? ORDER BY url", (connector_id,))]

    def get_connector_page(self, connector_id: str, url: str) -> dict | None:
        rows = self._run("SELECT * FROM connector_pages WHERE connector_id = ? AND url = ?",
                         (connector_id, url))
        return dict(rows[0]) if rows else None

    def upsert_connector_page(self, connector_id: str, url: str, document_id: str | None,
                              content_hash: str | None, title: str, now: float) -> None:
        self._run("INSERT INTO connector_pages (connector_id, url, document_id, content_hash, title, "
                  "first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?) "
                  "ON CONFLICT(connector_id, url) DO UPDATE SET document_id = excluded.document_id, "
                  "content_hash = excluded.content_hash, title = excluded.title, last_seen = excluded.last_seen",
                  (connector_id, url, document_id, content_hash, title, now, now))

    def touch_connector_page(self, connector_id: str, url: str, now: float) -> None:
        self._run("UPDATE connector_pages SET last_seen = ? WHERE connector_id = ? AND url = ?",
                  (now, connector_id, url))

    def delete_connector_page(self, connector_id: str, url: str) -> None:
        self._run("DELETE FROM connector_pages WHERE connector_id = ? AND url = ?", (connector_id, url))

    # ---------- dashboard ----------
    def stats(self) -> dict:
        row = self._run("""SELECT
            (SELECT COUNT(*) FROM sessions) AS sessions,
            (SELECT COUNT(*) FROM traces) AS traces,
            (SELECT COUNT(*) FROM traces WHERE status = 'error') AS errors,
            (SELECT AVG(duration_ms) FROM traces) AS avg_ms,
            (SELECT COUNT(*) FROM feedback WHERE rating > 0) AS thumbs_up,
            (SELECT COUNT(*) FROM feedback WHERE rating < 0) AS thumbs_down""")[0]
        return dict(row)
