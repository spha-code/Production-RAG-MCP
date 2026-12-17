"""Score the live chat backend's answers with RAGAS metrics.

    uv run python -m scripts.eval_ragas
    uv run python -m scripts.eval_ragas --metrics faithfulness,answer_relevancy
    uv run python -m scripts.eval_ragas --out eval_results.json

Sends every question in the dataset to the running backend's /chat endpoint
(with the answer cache disabled), then scores each answer with RAGAS. The
judge LLM is Gemini reached through its OpenAI-compatible endpoint, which
sidesteps the instructor/Gemini structured-output incompatibility.
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "scripts" / "eval_dataset.jsonl"

# Metrics that need retrieved contexts are meaningless when the backend
# answered from general knowledge (no sources); they are skipped per sample.
CONTEXT_METRICS = {"faithfulness", "context_precision", "context_recall"}

# Transient judge-API errors worth retrying (Gemini free-tier 429s/503s).
RETRYABLE_HINTS = (
    "429", "500", "502", "503", "504",
    "rate limit", "ratelimit", "quota", "overloaded", "unavailable",
    "timed out", "timeout", "connection",
)


class BackendChatError(RuntimeError):
    """The backend returned an error instead of an answer (HTTP 200 + mode="error")."""


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, BackendChatError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(hint in text for hint in RETRYABLE_HINTS)


async def with_retry(factory, attempts: int = 6, base_delay: float = 10.0):
    """Await factory() with exponential backoff on transient API errors.

    RAGAS runs structured-output calls through instructor, which only retries
    parse errors — a 429/503 from the Gemini endpoint surfaces immediately, so
    the harness handles the retries itself.
    """
    delay = base_delay
    for attempt in range(1, attempts + 1):
        try:
            return await factory()
        except Exception as exc:
            if attempt == attempts or not is_retryable(exc):
                raise
            print(f"    transient {type(exc).__name__}, retry {attempt}/{attempts - 1} in {delay:.0f}s", flush=True)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120)


def build_judge(model: str):
    """Return (ragas judge llm, async client) using Gemini's OpenAI-compatible API."""
    from openai import AsyncOpenAI, OpenAI
    from ragas.llms import llm_factory

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set — check .env")
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=4,
        timeout=120.0,
    )
    # AnswerRelevancy embeds statements via aembed_text(), which ragas rejects
    # for a synchronous client — embeddings get their own async client.
    async_client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=4,
        timeout=120.0,
    )
    return llm_factory(model, provider="openai", client=client), async_client


def build_metrics(judge, embeddings, names: list[str]):
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
        FactualCorrectness,
    )

    builders = {
        "faithfulness": lambda: Faithfulness(llm=judge),
        "answer_relevancy": lambda: AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=3),
        "context_precision": lambda: ContextPrecision(llm=judge),
        "context_recall": lambda: ContextRecall(llm=judge),
        "factual_correctness": lambda: FactualCorrectness(llm=judge),
    }
    return {name: builders[name]() for name in names}


def ask_chat(backend: str, query: str, k: int, timeout: float) -> dict:
    url = backend.rstrip("/") + "/chat"
    # The chat endpoint needs a signed-in user; the eval harness authenticates
    # with the backend's ADMIN_API_KEY (acts as a platform admin in the
    # default workspace).
    key = os.environ.get("ADMIN_API_KEY") or os.environ.get("RAG_API_KEY")
    headers = {"X-Admin-Key": key} if key else {}
    res = requests.post(url, json={"query": query, "k": k, "use_cache": False},
                        headers=headers, timeout=timeout)
    res.raise_for_status()
    data = res.json()
    answer = str(data.get("answer") or "")
    if data.get("mode") == "error" or answer.startswith("❌"):
        # Never score an error message as if it were an answer: it would look
        # like a wrong answer instead of the backend failure it really is.
        raise BackendChatError(f"backend error answer: {answer!r}")
    return data


def clean(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(value, 4)


async def score_sample(metrics, question, answer, contexts, reference):
    """Run every metric on one sample; returns {name: (value, reason)}."""
    out = {}
    for name, metric in metrics.items():
        if name in CONTEXT_METRICS and not contexts:
            out[name] = (None, "no retrieved contexts")
            continue

        async def call(name=name, metric=metric):
            if name == "faithfulness":
                return await metric.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
            if name == "answer_relevancy":
                return await metric.ascore(user_input=question, response=answer)
            if name == "context_precision":
                return await metric.ascore(user_input=question, reference=reference, retrieved_contexts=contexts)
            if name == "context_recall":
                return await metric.ascore(user_input=question, retrieved_contexts=contexts, reference=reference)
            if name == "factual_correctness":
                return await metric.ascore(response=answer, reference=reference)
            raise ValueError(f"unknown metric {name!r}")

        try:
            result = await with_retry(call)
            out[name] = (clean(result.value), result.reason)
        except Exception as exc:  # keep evaluating the rest of the sample
            out[name] = (None, f"{type(exc).__name__}: {exc}")
        await asyncio.sleep(1)  # gentle pacing between judge calls
    return out


def load_dataset(path: Path):
    samples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if not samples:
        sys.exit(f"No samples found in {path}")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="http://127.0.0.1:8010/api", help="backend base URL (…/api)")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL file with question + ground_truth")
    parser.add_argument("--model", default="gemini-flash-lite-latest", help="judge model for RAGAS")
    parser.add_argument("--k", type=int, default=5, help="chunks the chat endpoint should retrieve")
    parser.add_argument("--metrics", default=",".join(CONTEXT_METRICS | {"answer_relevancy", "factual_correctness"}),
                        help="comma-separated metric names (default: all)")
    parser.add_argument("--timeout", type=float, default=120, help="per-request timeout in seconds")
    parser.add_argument("--out", help="write full results as JSON to this path")
    args = parser.parse_args()

    names = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = set(names) - set(CONTEXT_METRICS | {"answer_relevancy", "factual_correctness"})
    if unknown:
        sys.exit(f"Unknown metrics: {', '.join(sorted(unknown))}")

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute() and not dataset_path.exists():
        dataset_path = REPO_ROOT / dataset_path
    samples = load_dataset(dataset_path)

    judge, async_client = build_judge(args.model)
    from ragas.embeddings import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(client=async_client, model="gemini-embedding-001")
    metrics = build_metrics(judge, embeddings, names)

    print(f"Backend : {args.backend}")
    print(f"Judge   : {args.model}")
    print(f"Dataset : {dataset_path} ({len(samples)} questions)")
    print(f"Metrics : {', '.join(names)}\n", flush=True)

    async def run_samples():
        results = []
        for i, sample in enumerate(samples, 1):
            question = sample["question"]
            reference = sample["ground_truth"]
            print(f"[{i}/{len(samples)}] {question}", flush=True)
            try:
                chat = await with_retry(
                    lambda: asyncio.to_thread(ask_chat, args.backend, question, args.k, args.timeout))
            except requests.RequestException as exc:
                sys.exit(f"Chat request failed for {question!r}: {exc}")
            except BackendChatError as exc:
                print(f"       backend error after retries: {exc}", flush=True)
                results.append({
                    "question": question,
                    "ground_truth": reference,
                    "mode": "error",
                    "answer": str(exc),
                    "n_sources": 0,
                    "scores": {n: None for n in names},
                    "reasons": {n: str(exc) for n in names},
                    "error": str(exc),
                })
                continue
            answer = chat.get("answer", "")
            contexts = [s["chunk"] for s in chat.get("sources", [])]
            scores = await score_sample(metrics, question, answer, contexts, reference)
            shown = ", ".join(f"{n}={v if v is not None else 'n/a'}" for n, (v, _) in scores.items())
            print(f"       mode={chat.get('mode')} sources={len(contexts)} | {shown}", flush=True)
            results.append({
                "question": question,
                "ground_truth": reference,
                "mode": chat.get("mode"),
                "answer": answer,
                "n_sources": len(contexts),
                "scores": {n: v for n, (v, _) in scores.items()},
                "reasons": {n: r for n, (_, r) in scores.items()},
            })
            await asyncio.sleep(2)  # pacing between samples
        return results

    results = asyncio.run(run_samples())

    print("\n=== Averages ===", flush=True)
    averages = {}
    for name in names:
        values = [r["scores"][name] for r in results if r["scores"].get(name) is not None]
        averages[name] = round(sum(values) / len(values), 4) if values else None
        shown = averages[name] if averages[name] is not None else "n/a"
        print(f"{name:<22} {shown}  (n={len(values)})", flush=True)

    if args.out:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": args.backend,
            "judge_model": args.model,
            "dataset": str(dataset_path),
            "averages": averages,
            "results": results,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull results written to {args.out}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nDone in {time.time() - t0:.0f}s", flush=True)