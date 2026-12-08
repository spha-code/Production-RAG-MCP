# backend/tracing.py - LangSmith-style traces: one trace per request, nested spans
"""
    trace = Trace("chat", session_id=..., input={"query": q})
    with trace.span("retrieve", input={"k": 3}) as span:
        hits = ...
        span.output = {"hits": [...]}
    trace.finish(output={"answer": a})
    store.save_trace(*trace.export())

Each span records its name, parent, start, duration, input, output and any
error. Saved to SQLite (backend/store.py), shown on the admin page.
"""
import time
import traceback
import uuid
from contextlib import contextmanager

MAX_TEXT = 4000   # long values (prompts, chunks) are cut so traces stay small


def _trim(value):
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"… [+{len(value) - MAX_TEXT} chars]"
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_trim(v) for v in value]
    return value


class Span:
    def __init__(self, key: int, name: str, parent: int | None, input=None):
        self.key, self.name, self.parent = key, name, parent
        self.input, self.output = input, None
        self.status, self.error = "ok", None
        self.started_at = time.time()
        self._t0 = time.perf_counter()
        self.duration_ms = 0.0

    def to_dict(self) -> dict:
        return {"key": self.key, "name": self.name, "parent": self.parent,
                "started_at": self.started_at, "duration_ms": round(self.duration_ms, 2),
                "input": _trim(self.input), "output": _trim(self.output),
                "status": self.status, "error": self.error}


class Trace:
    def __init__(self, name: str, session_id: str | None = None, input=None):
        self.id = uuid.uuid4().hex
        self.name, self.session_id, self.input = name, session_id, input
        self.output, self.meta = None, {}
        self.status, self.error = "ok", None
        self.started_at = time.time()
        self._t0 = time.perf_counter()
        self.duration_ms = 0.0
        self._spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str, input=None):
        parent = self._stack[-1].key if self._stack else None
        s = Span(len(self._spans), name, parent, input)
        self._spans.append(s)
        self._stack.append(s)
        try:
            yield s
        except Exception as e:
            s.status, s.error = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            s.duration_ms = (time.perf_counter() - s._t0) * 1000
            self._stack.pop()

    def finish(self, output=None, error: BaseException | None = None):
        self.output = output
        if error is not None:
            self.status = "error"
            self.error = "".join(traceback.format_exception_only(type(error), error)).strip()
        self.duration_ms = (time.perf_counter() - self._t0) * 1000

    def export(self) -> tuple[dict, list[dict]]:
        trace = {"id": self.id, "session_id": self.session_id, "name": self.name,
                 "input": _trim(self.input), "output": _trim(self.output),
                 "status": self.status, "error": self.error, "started_at": self.started_at,
                 "duration_ms": round(self.duration_ms, 2), "meta": _trim(self.meta)}
        return trace, [s.to_dict() for s in self._spans]


class NoTrace(Trace):
    """Used when a caller does not trace (e.g. /search): spans still run, nothing is kept."""
    def __init__(self):
        super().__init__("untraced")
