# backend/audit.py - append-only audit trail helper (Phase 0 · PR 3)
"""One line per notable action: who (user id + email / admin-key / anonymous),
where (workspace), what (action), on what (target) and optional JSON detail.

Writing an audit row must never break the request it describes, so failures
are logged and swallowed.
"""


def log(store, actor: dict | None, action: str, target: str = "", detail=None,
        workspace_id: str | None = None, actor_label: str | None = None) -> None:
    try:
        actor = actor or {}
        label = actor_label or actor.get("email") or ("admin-key" if actor.get("machine") else "anonymous")
        store.add_audit(actor.get("id"), label, workspace_id, action, target, detail)
    except Exception as exc:                      # audit is best-effort
        print(f"⚠️ Audit log failed for {action}: {type(exc).__name__}: {exc}")
