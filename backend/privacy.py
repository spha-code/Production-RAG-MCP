# backend/privacy.py - PII / secret redaction for stored traces
"""Trace inputs and outputs are kept for debugging, but emails, phone numbers,
card-like numbers and API keys/tokens should not be stored in clear text.
Redaction is applied when a trace is saved (Store.save_trace); the conversation
itself is untouched so answers and follow-up context keep working.

TRACE_REDACTION_ENABLED=false turns it off; retention is controlled by
TRACE_RETENTION_DAYS / AUDIT_RETENTION_DAYS.
"""
import os
import re
import time

_PATTERNS = [
    # API keys / tokens (Google, OpenAI-style, GitHub, Bearer)
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED_TOKEN]"),
    # email addresses
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # card-like numbers: 13-16 digits, optionally grouped by spaces/dashes
    (re.compile(r"\b(?:\d[ \-]?){12,15}\d\b"), "[REDACTED_NUMBER]"),
    # international phone numbers (+49 30 1234567, +1-555-...) and long local runs
    (re.compile(r"(?<!\w)\+\d[\d\s\-()]{7,}\d\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b0\d{2,4}[\s\-/]\d{3,}[\s\-/]?\d*\b"), "[REDACTED_PHONE]"),
]


def enabled() -> bool:
    return os.getenv("TRACE_REDACTION_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")


def redact(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_obj(value):
    """Recursively redact strings inside dicts/lists/tuples (JSON-like data)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_obj(v) for v in value]
    return value


def retention_days(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def trace_retention_days() -> int:
    """TRACE_RETENTION_DAYS (default 30; 0 = keep forever)."""
    return retention_days("TRACE_RETENTION_DAYS", 30)


def audit_retention_days() -> int:
    """AUDIT_RETENTION_DAYS for audit log and usage events (default 365; 0 = forever)."""
    return retention_days("AUDIT_RETENTION_DAYS", 365)


def run_retention(store, reason: str = "startup") -> dict:
    """Delete traces/feedback, audit rows and usage events older than their
    retention windows. Returns how many rows of each kind were removed."""
    now = time.time()
    trace_days = trace_retention_days()
    audit_days = audit_retention_days()
    result = store.prune_old_data(
        trace_cutoff=now - trace_days * 86400 if trace_days else None,
        audit_cutoff=now - audit_days * 86400 if audit_days else None,
        usage_cutoff=now - audit_days * 86400 if audit_days else None,
    )
    if any(result.values()):
        print(f"🧹 Retention ({reason}): removed {result}")
    return result
