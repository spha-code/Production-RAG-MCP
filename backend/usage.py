# backend/usage.py - token/cost accounting and daily quotas (Phase 0 · PR 3)
"""Every chat request is recorded in usage_events with token counts and an
estimated USD cost. Quotas are checked before a chat request runs:

- daily request quota per user (workspace override, else DAILY_REQUEST_QUOTA,
  default 500; 0 = unlimited)
- daily cost budget per workspace in USD (workspace override, else
  DAILY_COST_BUDGET_USD, default 10.0; 0 = unlimited)

Both reset at 00:00 UTC. Prices are approximate estimates for Gemini models
(USD per 1M tokens); local models cost 0. Adjust PRICES when provider prices
change — costs here are for budgets/visibility, not billing.
"""
import os
from datetime import datetime, UTC

from fastapi import HTTPException

# Longest prefix wins. (input $/1M, output $/1M)
PRICES = {
    "gemini-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash": (0.30, 2.50),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-pro": (1.25, 10.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-pro": (1.25, 10.00),
    "gemini-3": (0.30, 2.50),
    "gemini-4": (0.50, 4.00),
    "local": (0.0, 0.0),
    "": (0.0, 0.0),
}


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


def default_request_quota() -> int:
    """DAILY_REQUEST_QUOTA per user per day (0 = unlimited); read per request."""
    return int(_env_number("DAILY_REQUEST_QUOTA", 500))


def default_cost_budget() -> float:
    """DAILY_COST_BUDGET_USD per workspace per day (0 = unlimited); read per request."""
    return _env_number("DAILY_COST_BUDGET_USD", 10.0)


def price_for(model: str | None) -> tuple[float, float]:
    name = (model or "").lower()
    for prefix in sorted(PRICES, key=len, reverse=True):
        if prefix and name.startswith(prefix):
            return PRICES[prefix]
    return (0.30, 2.50) if name.startswith("gemini") else (0.0, 0.0)


def estimate_cost(model: str | None, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return round((input_tokens or 0) * p_in / 1_000_000 + (output_tokens or 0) * p_out / 1_000_000, 6)


def day_bounds(now: float | None = None) -> tuple[float, float]:
    """UTC midnight timestamps for today: (start, start of tomorrow)."""
    now = now if now is not None else datetime.now(UTC).timestamp()
    dt = datetime.fromtimestamp(now, UTC)
    start = dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    return start, start + 86400


def effective_limits(store, workspace: dict | None) -> tuple[int, float]:
    """(daily_request_quota_per_user, daily_cost_budget_per_workspace)."""
    workspace = workspace or {}
    req = workspace.get("daily_request_quota")
    budget = workspace.get("daily_cost_budget_usd")
    req = default_request_quota() if req is None else int(req)
    budget = default_cost_budget() if budget is None else float(budget)
    return req, budget


def check_quota(store, actor: dict, workspace_id: str) -> None:
    """Raise 429 when the user's daily request quota or the workspace's daily
    cost budget is reached. Machine actors (ADMIN_API_KEY) are not limited."""
    if actor.get("machine"):
        return
    start, end = day_bounds()
    workspace = store.get_workspace(workspace_id)
    req_quota, cost_budget = effective_limits(store, workspace)
    retry = max(1, int(end - datetime.now(UTC).timestamp()))

    if req_quota > 0 and actor.get("id"):
        used = store.count_user_requests(actor["id"], start)
        if used >= req_quota:
            raise HTTPException(
                429,
                f"Daily request quota reached ({used}/{req_quota}) for your account. "
                "It resets at 00:00 UTC.",
                headers={"Retry-After": str(retry)},
            )
    if cost_budget > 0:
        spent = store.workspace_cost_since(workspace_id, start)
        if spent >= cost_budget:
            raise HTTPException(
                429,
                f"Daily cost budget reached for this workspace (${spent:.4f} of ${cost_budget:.2f}). "
                "It resets at 00:00 UTC.",
                headers={"Retry-After": str(retry)},
            )


def report(store, days: int = 14, workspace_id: str | None = None) -> dict:
    """Usage summary for the admin page: today's totals, per user, per model, per day."""
    start, _ = day_bounds()
    since = start - max(0, days - 1) * 86400
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "defaults": {"daily_request_quota": default_request_quota(),
                     "daily_cost_budget_usd": default_cost_budget()},
        "totals_today": store.usage_totals(start, workspace_id=workspace_id),
        "totals_window": store.usage_totals(since, workspace_id=workspace_id),
        "by_user": store.usage_by_user(start, workspace_id=workspace_id),
        "by_model": store.usage_by_model(since, workspace_id=workspace_id),
        "by_day": store.usage_by_day(since, workspace_id=workspace_id),
    }
