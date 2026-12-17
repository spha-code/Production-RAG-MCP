# backend/pg_store.py - PostgreSQL compatibility layer for Store (Phase 1 · PR 7)
"""
Store's SQL is written in SQLite's dialect. This module lets the same methods run
against PostgreSQL without maintaining a second copy of every query:

  * `?` placeholders become `%s`
  * `INSERT OR IGNORE` becomes `INSERT ... ON CONFLICT DO NOTHING`
  * `INSERT OR REPLACE` becomes `INSERT ... ON CONFLICT (<pk>) DO UPDATE`
  * `LIKE` becomes case-insensitive `ILIKE`
  * SQLite's `date(ts, 'unixepoch')` becomes a UTC to_char expression
  * unique violations are re-raised as sqlite3.IntegrityError (Store catches it)

The schema is the same SQLite DDL converted to PostgreSQL types (SERIAL ids,
DOUBLE PRECISION timestamps). One connection guarded by Store's lock is enough
for a single backend process; Postgres handles the real concurrency.
"""
import re
import sqlite3

# Tables that use INSERT OR REPLACE and their conflict target.
_REPLACE_PK = {"traces": "id", "session_shares": "token"}


def _split_sql(sql: str) -> list[str]:
    """Split a script on top-level semicolons, respecting single-quoted strings."""
    parts, buf, quoted = [], [], False
    for ch in sql:
        if ch == "'":
            quoted = not quoted
        if ch == ";" and not quoted:
            statement = "".join(buf).strip()
            if statement:
                parts.append(statement)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _adapt_insert(sql: str) -> str:
    """Rewrite SQLite's INSERT OR IGNORE / INSERT OR REPLACE forms."""
    match = re.match(r"\s*INSERT\s+OR\s+(IGNORE|REPLACE)\s+INTO\s+(\w+)\s*\(([^)]*)\)", sql, re.I)
    if not match:
        return sql
    kind, table, columns = match.group(1).upper(), match.group(2), match.group(3)
    cols = [c.strip().strip('"') for c in columns.split(",")]
    rest = sql[match.end():]
    head = f"INSERT INTO {table} ({columns}){rest}"
    if "ON CONFLICT" in rest.upper():
        return head
    if kind == "IGNORE":
        return head.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
    pk = _REPLACE_PK.get(table, cols[0])
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != pk)
    if not updates:
        return head.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
    return head.rstrip().rstrip(";") + f" ON CONFLICT ({pk}) DO UPDATE SET {updates}"


def adapt_sql(sql: str) -> str:
    """Translate one SQLite-dialect statement into PostgreSQL."""
    out = _adapt_insert(sql)
    pieces, buf, quoted = [], [], False
    for ch in out:
        if ch == "'":
            quoted = not quoted
        if ch == "?" and not quoted:
            buf.append("%s")
        else:
            buf.append(ch)
    out = "".join(buf)

    # SQLite date function (includes a quoted literal, so replace it before
    # splitting on quoted strings).
    out = re.sub(r"\bdate\(\s*ts\s*,\s*'unixepoch'\s*\)",
                 "to_char(to_timestamp(ts) AT TIME ZONE 'UTC', 'YYYY-MM-DD')", out, flags=re.I)
    # Replace LIKE with case-insensitive ILIKE outside single-quoted literals.
    segments = re.split(r"('(?:[^']|'')*')", out)
    for i in range(0, len(segments), 2):
        segments[i] = re.sub(r"\bLIKE\b", "ILIKE", segments[i])
    return "".join(segments)


def pg_schema(sqlite_schema: str) -> str:
    """Convert the SQLite schema DDL to PostgreSQL."""
    out = sqlite_schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
    out = re.sub(r"\bREAL\b", "DOUBLE PRECISION", out)
    return out


class _PgCursor:
    """Small sqlite3.Cursor stand-in: fetchall() returns [] for commands that
    have no result set (SQLite does, PostgreSQL raises without this wrapper)."""

    def __init__(self, cursor):
        self._cursor = cursor

    def fetchall(self):
        if self._cursor.description is None:
            return []
        return self._cursor.fetchall()

    def fetchone(self):
        if self._cursor.description is None:
            return None
        return self._cursor.fetchone()

    def __iter__(self):
        return iter(self.fetchall())


class PostgresConnection:
    """sqlite3.Connection-compatible wrapper used by Store when DATABASE_URL
    points at PostgreSQL."""

    def __init__(self, dsn: str):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:          # pragma: no cover - dependency is declared
            raise RuntimeError("DATABASE_URL points at PostgreSQL but psycopg is not installed") from exc
        self._psycopg = psycopg
        self._conn = psycopg.connect(dsn, row_factory=dict_row, connect_timeout=10)

    def execute(self, sql, params=()):
        try:
            cur = self._conn.cursor()
            cur.execute(adapt_sql(sql), params)
            return _PgCursor(cur)
        except self._psycopg.errors.UniqueViolation as exc:
            self._conn.rollback()
            raise sqlite3.IntegrityError(str(exc)) from exc
        except Exception:
            self._conn.rollback()
            raise

    def executescript(self, script: str) -> None:
        try:
            with self._conn.cursor() as cur:
                for statement in _split_sql(script):
                    if statement.strip():
                        cur.execute(statement)
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
