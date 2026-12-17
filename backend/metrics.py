# backend/metrics.py - Prometheus metrics (Phase 1 · PR 3)
"""A dedicated Prometheus registry (so tests and embedded use stay clean) with
counters/histograms for HTTP traffic, chat answers, LLM tokens/cost, cache,
web search, ingestion jobs and connector syncs.

Scrape `GET /metrics` (backend) or `/api/metrics` (dev server). The endpoint is
admin-protected unless METRICS_PUBLIC=true; in Docker nginx blocks /api/metrics
from the public port, and Prometheus scrapes the backend directly on the
internal network.
"""
import re

from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram,
                               generate_latest)

REGISTRY = CollectorRegistry()

HTTP_REQUESTS = Counter(
    "rag_http_requests_total", "HTTP requests", ["method", "path", "status"], registry=REGISTRY)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds", "HTTP request latency", ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120), registry=REGISTRY)
CHAT_REQUESTS = Counter(
    "rag_chat_requests_total", "Chat requests by mode, agent and cache result",
    ["mode", "agent", "cached"], registry=REGISTRY)
CHAT_LATENCY = Histogram(
    "rag_chat_latency_seconds", "Chat request end-to-end latency",
    buckets=(0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120), registry=REGISTRY)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total", "LLM tokens used", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter(
    "rag_llm_cost_usd_total", "Estimated LLM cost in USD", ["model"], registry=REGISTRY)
CACHE_EVENTS = Counter(
    "rag_cache_events_total", "Semantic cache events", ["result"], registry=REGISTRY)
WEB_SEARCH = Counter(
    "rag_web_search_requests_total", "Web search outcomes", ["outcome"], registry=REGISTRY)
INGEST_JOBS = Counter(
    "rag_ingest_jobs_total", "Ingestion job outcomes", ["status"], registry=REGISTRY)
CONNECTOR_SYNCS = Counter(
    "rag_connector_syncs_total", "Connector sync outcomes", ["status"], registry=REGISTRY)
TOOL_CALLS = Counter(
    "rag_tool_calls_total", "Deterministic tool calls", ["tool"], registry=REGISTRY)

# Collapse dynamic ids (32+ hex chars / UUIDs) so path labels stay low-cardinality.
_ID_RE = re.compile(r"/(?:[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}|[0-9a-fA-F]{16,})(?=/|$)")


def route_label(path: str) -> str:
    """Normalised route path for metric labels, e.g. /sessions/:id."""
    label = _ID_RE.sub("/:id", path or "/")
    return label[:120] or "/"


def render() -> bytes:
    return generate_latest(REGISTRY)


__all__ = ["REGISTRY", "CONTENT_TYPE_LATEST", "render", "route_label", "HTTP_REQUESTS",
           "HTTP_LATENCY", "CHAT_REQUESTS", "CHAT_LATENCY", "LLM_TOKENS", "LLM_COST",
           "CACHE_EVENTS", "WEB_SEARCH", "INGEST_JOBS", "CONNECTOR_SYNCS", "TOOL_CALLS"]
