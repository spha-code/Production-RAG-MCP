"""Score the RAG app's answers with RAGAS, using a local LLM as the judge.

Needs two servers running:
  - the backend   (default http://127.0.0.1:8000), which answers with Gemini
  - llama-server  (default http://127.0.0.1:8081/v1), the judge model

Run:  uv run python -m eval.run_eval
"""
import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

import requests
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

HERE = Path(__file__).parent
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "source_hit"]


# ------------------------------------------------------------
# 1. Ask the app
# ------------------------------------------------------------
def ask_app(backend: str, question: str, k: int) -> dict:
    """Answer one question through /chat (cache off) and collect the full
    text of the chunks that were sent to the model."""
    r = requests.post(
        f"{backend}/chat",
        json={"query": question, "k": k, "use_cache": False},
        timeout=300,
    )
    r.raise_for_status()
    chat = r.json()

    # /chat returns only the first 300 characters of each chunk; /search runs
    # the same retrieval and returns them whole.
    hits = requests.post(
        f"{backend}/search", json={"query": question, "k": k}, timeout=60
    ).json()
    contexts = []
    for s in chat.get("sources", []):
        full = next((h["chunk"] for h in hits if h["chunk"].startswith(s["chunk"])), None)
        contexts.append(full or s["chunk"])

    files = [s.get("file") for s in chat.get("sources", [])]
    return {"answer": chat["answer"], "mode": chat.get("mode"), "contexts": contexts, "files": files}


def source_hit(expected: list[str] | None, retrieved: list[str]) -> float | None:
    """Share of the expected documents that appear among the retrieved chunks.
    No LLM: a plain check of file names. None when the question lists no sources."""
    if not expected:
        return None
    return round(sum(f in retrieved for f in expected) / len(expected), 3)


# ------------------------------------------------------------
# 2. Judge the answer
# ------------------------------------------------------------
async def score(sample: dict, metrics: dict, gate: asyncio.Semaphore) -> dict:
    """Run every metric that applies to this sample. A metric that fails
    (e.g. the judge returns malformed JSON) scores None instead of aborting."""
    q, a, ctx, ref = sample["question"], sample["answer"], sample["contexts"], sample["reference"]

    jobs = {"answer_relevancy": lambda: metrics["answer_relevancy"].ascore(user_input=q, response=a)}
    if ctx:
        jobs["faithfulness"] = lambda: metrics["faithfulness"].ascore(
            user_input=q, response=a, retrieved_contexts=ctx)
        if ref:
            jobs["context_precision"] = lambda: metrics["context_precision"].ascore(
                user_input=q, reference=ref, retrieved_contexts=ctx)
            jobs["context_recall"] = lambda: metrics["context_recall"].ascore(
                user_input=q, retrieved_contexts=ctx, reference=ref)

    async def run(name, job):
        async with gate:
            try:
                return name, round(float((await job()).value), 3)
            except Exception as e:
                print(f"   ⚠️ {name} failed: {str(e)[:120]}")
                return name, None

    scores = dict(await asyncio.gather(*(run(n, j) for n, j in jobs.items())))
    scores["source_hit"] = source_hit(sample.get("sources"), sample.get("files", []))
    return scores


# ------------------------------------------------------------
# 3. Report
# ------------------------------------------------------------
def average(rows: list[dict], metric: str) -> float | None:
    values = [r["scores"].get(metric) for r in rows]
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def print_table(rows: list[dict]) -> None:
    short = {"faithfulness": "faith", "answer_relevancy": "relev",
             "context_precision": "c.prec", "context_recall": "c.rec", "source_hit": "src"}
    print("\n" + f"{'#':>2}  {'mode':<8}" + "".join(f"{short[m]:>8}" for m in METRICS) + "  question")
    for i, r in enumerate(rows, 1):
        cells = "".join(
            f"{r['scores'][m]:>8.2f}" if r["scores"].get(m) is not None else f"{'-':>8}"
            for m in METRICS
        )
        print(f"{i:>2}  {str(r['mode']):<8}{cells}  {r['question'][:50]}")
    print(f"{'':>2}  {'AVERAGE':<8}" + "".join(
        f"{average(rows, m):>8.2f}" if average(rows, m) is not None else f"{'-':>8}"
        for m in METRICS
    ))


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="http://127.0.0.1:8000")
    p.add_argument("--judge-url", default="http://127.0.0.1:8081/v1")
    p.add_argument("--judge-model", default="qwen4")
    p.add_argument("--testset", default=str(HERE / "testset.json"))
    p.add_argument("--k", type=int, default=3, help="chunks per question, as the web UI uses")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--parallel", type=int, default=2, help="judge calls at once")
    p.add_argument("--label", default="", help="added to the result file name, e.g. 'rerank'")
    args = p.parse_args()

    testset = json.loads(Path(args.testset).read_text(encoding="utf-8"))[: args.limit]

    # The judge: any OpenAI-compatible server. Thinking is turned off: it makes
    # Qwen-style models several times slower without better JSON verdicts.
    client = AsyncOpenAI(base_url=args.judge_url, api_key="local")
    llm = llm_factory(
        args.judge_model, provider="openai", client=client, temperature=0, max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }
    gate = asyncio.Semaphore(args.parallel)
    health = requests.get(f"{args.backend}/health", timeout=10).json()
    rerank, hybrid = health.get("rerank"), health.get("hybrid")
    print(f"Backend rerank: {rerank}, hybrid: {hybrid}")

    started = time.time()
    rows = []
    for i, item in enumerate(testset, 1):
        print(f"[{i}/{len(testset)}] {item['question']}")
        sample = {**item, **ask_app(args.backend, item["question"], args.k)}
        sample["scores"] = await score(sample, metrics, gate)
        print(f"   mode={sample['mode']}  {sample['scores']}")
        rows.append(sample)

    print_table(rows)
    minutes = round((time.time() - started) / 60, 1)
    print(f"\n{len(rows)} questions in {minutes} min")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y-%m-%d_%H%M") + (f"_{args.label}" if args.label else "")
    out = out_dir / f"{name}.json"
    out.write_text(json.dumps({
        "run": {"date": datetime.now().isoformat(timespec="seconds"), "label": args.label,
                "judge": args.judge_model, "k": args.k, "rerank": rerank, "hybrid": hybrid, "minutes": minutes},
        "averages": {m: average(rows, m) for m in METRICS},
        "samples": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
