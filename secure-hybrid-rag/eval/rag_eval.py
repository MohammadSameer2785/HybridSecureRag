"""Retrieval (BM25 vs. Vector vs. Hybrid RRF) and Generation evaluation suite."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Allow running directly via `python eval/rag_eval.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.cache as cache_mod
from src.cache import SemanticCacheManager
from src.config import settings
from src.graph import build_graph
from src.llm import generate_answer
from src.retrievers import bm25_search, reciprocal_rank_fusion, vector_search

DATASET_PATH = PROJECT_ROOT / "eval" / "rag_dataset.json"
JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "rag_eval.json"
MD_REPORT_PATH = PROJECT_ROOT / "reports" / "rag_eval_report.md"


def _compute_retrieval_metrics(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int,
) -> dict[str, float]:
    """Compute Hit@k, Recall@k, Precision@k, and Reciprocal Rank for one query."""
    top_k = retrieved_sources[:k]
    expected_set = set(expected_sources)

    hit = 1.0 if any(src in expected_set for src in top_k) else 0.0
    matched_unique = {src for src in top_k if src in expected_set}
    recall = len(matched_unique) / len(expected_set) if expected_set else 0.0
    precision = sum(1 for src in top_k if src in expected_set) / len(top_k) if top_k else 0.0

    rr = 0.0
    for rank, src in enumerate(top_k, start=1):
        if src in expected_set:
            rr = 1.0 / rank
            break

    return {
        "hit_at_k": hit,
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": rr,
    }


def evaluate_retrieval(dataset: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Compare BM25-only, Vector-only, and Hybrid RRF retrieval across the dataset."""
    modes = ("bm25", "vector", "hybrid_rrf")
    aggregates: dict[str, dict[str, list[float]]] = {
        m: {"hit": [], "recall": [], "precision": [], "mrr": [], "latency_ms": []}
        for m in modes
    }
    per_query: list[dict[str, Any]] = []

    for case in dataset:
        q = case["query"]
        expected = case["expected_sources"]

        t0 = time.perf_counter()
        bm25_docs = bm25_search(q, k=max(k, settings.retriever_k))
        bm25_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        vec_docs = vector_search(q, k=max(k, settings.retriever_k))
        vec_ms = round((time.perf_counter() - t1) * 1000, 2)

        t2 = time.perf_counter()
        fused_docs = reciprocal_rank_fusion(vec_docs, bm25_docs, k=settings.rrf_k, top_n=k)
        rrf_ms = round(bm25_ms + vec_ms + (time.perf_counter() - t2) * 1000, 2)

        mode_docs = {
            "bm25": (bm25_docs[:k], bm25_ms),
            "vector": (vec_docs[:k], vec_ms),
            "hybrid_rrf": (fused_docs[:k], rrf_ms),
        }

        query_record: dict[str, Any] = {
            "id": case["id"],
            "query_type": case["query_type"],
            "query": q,
            "expected_sources": expected,
        }

        for mode, (docs, lat_ms) in mode_docs.items():
            sources = [d["source"] for d in docs]
            m = _compute_retrieval_metrics(sources, expected, k=k)
            aggregates[mode]["hit"].append(m["hit_at_k"])
            aggregates[mode]["recall"].append(m["recall_at_k"])
            aggregates[mode]["precision"].append(m["precision_at_k"])
            aggregates[mode]["mrr"].append(m["mrr"])
            aggregates[mode]["latency_ms"].append(lat_ms)
            query_record[mode] = {**m, "latency_ms": lat_ms, "top_sources": sources}

        per_query.append(query_record)

    summary = {}
    for mode, vals in aggregates.items():
        n = len(vals["hit"]) or 1
        summary[mode] = {
            f"hit_rate_at_{k}_pct": round((sum(vals["hit"]) / n) * 100, 2),
            f"recall_at_{k}_pct": round((sum(vals["recall"]) / n) * 100, 2),
            f"precision_at_{k}_pct": round((sum(vals["precision"]) / n) * 100, 2),
            "mrr": round(sum(vals["mrr"]) / n, 4),
            "avg_latency_ms": round(sum(vals["latency_ms"]) / n, 2),
        }

    return {"k": k, "summary": summary, "per_query": per_query}


def _judge_generation(query: str, context_text: str, answer: str) -> dict[str, int]:
    """Optional LLM-as-a-Judge scoring Faithfulness and Relevance from 1 to 5."""
    prompt = (
        "Score the Assistant Answer from 1 to 5 on:\n"
        "- faithfulness: Is every claim supported by the Context?\n"
        "- relevance: Does the answer directly address the Query?\n\n"
        f"Context:\n{context_text}\n\nQuery: {query}\nAnswer: {answer}\n\n"
        'Respond with ONLY valid JSON: {"faithfulness": <1-5>, "relevance": <1-5>}'
    )
    res = generate_answer(prompt)
    match = re.search(r"\{.*\}", res.answer, flags=re.DOTALL)
    if not match:
        return {"faithfulness": 0, "relevance": 0}
    try:
        parsed = json.loads(match.group(0))
        return {
            "faithfulness": int(parsed.get("faithfulness", 0)),
            "relevance": int(parsed.get("relevance", 0)),
        }
    except Exception:
        return {"faithfulness": 0, "relevance": 0}


def evaluate_generation(
    dataset: list[dict[str, Any]],
    use_llm_judge: bool = False,
) -> dict[str, Any]:
    """Run end-to-end generation evaluation on the Hybrid RAG graph (cache bypassed)."""
    prev_cache = settings.enable_cache
    settings.enable_cache = False

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_mod._cache_instance = SemanticCacheManager(db_path=Path(tmp_dir) / "rag_eval.db")
        graph = build_graph()

        for idx, case in enumerate(dataset, start=1):
            start_ts = time.perf_counter()
            state = graph.invoke(
                {
                    "query": case["query"],
                    "request_start_ts": start_ts,
                    "security_flagged": False,
                    "security_blocked": False,
                    "security_reasons": [],
                }
            )
            answer = state.get("answer", "")
            facts = case.get("expected_facts", [])
            matched_facts = [f for f in facts if re.search(f, answer, flags=re.IGNORECASE)]
            fact_recall = round(len(matched_facts) / len(facts), 4) if facts else 1.0
            has_citation = bool(re.search(r"\[[^\]]+\.md", answer))

            judge_scores = {"faithfulness": None, "relevance": None}
            if use_llm_judge:
                ctx = "\n".join(d["text"] for d in state.get("fused_docs", []))
                judge_scores = _judge_generation(case["query"], ctx, answer)

            print(
                f"[{idx}/{len(dataset)}] {case['id']}: fact_recall={fact_recall:.2f} | "
                f"cited={has_citation} | llm={state.get('latency_ms', 0)} ms"
            )

            results.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "fact_recall": fact_recall,
                    "matched_facts": matched_facts,
                    "expected_facts": facts,
                    "has_citation": has_citation,
                    "input_tokens": state.get("input_tokens", 0),
                    "output_tokens": state.get("output_tokens", 0),
                    "llm_latency_ms": state.get("latency_ms", 0.0),
                    "total_latency_ms": state.get("total_latency_ms", 0.0),
                    "estimated_cost_usd": state.get("estimated_cost_usd", 0.0),
                    "judge_faithfulness": judge_scores["faithfulness"],
                    "judge_relevance": judge_scores["relevance"],
                    "answer": answer,
                }
            )

    settings.enable_cache = prev_cache

    n = len(results) or 1
    summary: dict[str, Any] = {
        "total_queries": len(results),
        "avg_fact_recall_pct": round((sum(r["fact_recall"] for r in results) / n) * 100, 2),
        "citation_rate_pct": round((sum(1 for r in results if r["has_citation"]) / n) * 100, 2),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in results) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in results) / n, 1),
        "avg_llm_latency_ms": round(sum(r["llm_latency_ms"] for r in results) / n, 2),
        "avg_total_latency_ms": round(sum(r["total_latency_ms"] for r in results) / n, 2),
        "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in results), 6),
    }

    if use_llm_judge:
        valid_f = [r["judge_faithfulness"] for r in results if r["judge_faithfulness"]]
        valid_r = [r["judge_relevance"] for r in results if r["judge_relevance"]]
        summary["avg_judge_faithfulness"] = round(sum(valid_f) / len(valid_f), 2) if valid_f else 0.0
        summary["avg_judge_relevance"] = round(sum(valid_r) / len(valid_r), 2) if valid_r else 0.0

    return {"summary": summary, "per_query": results}


def write_markdown_report(report: dict[str, Any]) -> None:
    """Write a clean Markdown summary to reports/rag_eval_report.md."""
    ret = report["retrieval"]
    k = ret["k"]
    lines = [
        "# RAG Evaluation Report: Retrieval & Generation",
        "",
        f"## 1. Retrieval Comparison (Top-K = {k})",
        "",
        f"| Mode | Hit Rate@{k} | Recall@{k} | Precision@{k} | MRR | Avg Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode, stats in ret["summary"].items():
        lines.append(
            f"| `{mode}` | {stats[f'hit_rate_at_{k}_pct']}% | {stats[f'recall_at_{k}_pct']}% | "
            f"{stats[f'precision_at_{k}_pct']}% | {stats['mrr']} | {stats['avg_latency_ms']} ms |"
        )

    if report.get("generation"):
        gen = report["generation"]["summary"]
        lines.extend(
            [
                "",
                "## 2. Generation Quality & Efficiency",
                "",
                "| Metric | Value |",
                "| :--- | :---: |",
                f"| **Total Queries** | {gen['total_queries']} |",
                f"| **Avg Ground-Truth Fact Recall** | {gen['avg_fact_recall_pct']}% |",
                f"| **Source Citation Rate** | {gen['citation_rate_pct']}% |",
                f"| **Avg Input / Output Tokens** | {gen['avg_input_tokens']} / {gen['avg_output_tokens']} |",
                f"| **Avg LLM Latency** | {gen['avg_llm_latency_ms']} ms |",
                f"| **Avg Total Latency** | {gen['avg_total_latency_ms']} ms |",
                f"| **Total Estimated Cost** | ${gen['total_cost_usd']:.6f} |",
            ]
        )
        if "avg_judge_faithfulness" in gen:
            lines.append(f"| **LLM Judge Faithfulness (1-5)** | {gen['avg_judge_faithfulness']} |")
            lines.append(f"| **LLM Judge Relevance (1-5)** | {gen['avg_judge_relevance']} |")

    MD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Retrieval (BM25 vs Vector vs Hybrid) and Generation.")
    parser.add_argument("--k", type=int, default=settings.top_k, help="Top-K cutoff for retrieval metrics.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation evaluation (offline).")
    parser.add_argument("--llm-judge", action="store_true", help="Enable LLM-as-a-Judge faithfulness/relevance.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of queries.")
    args = parser.parse_args()

    dataset: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.limit is not None:
        dataset = dataset[:args.limit]

    print(f"Running retrieval evaluation on {len(dataset)} queries (k={args.k})...")
    retrieval_res = evaluate_retrieval(dataset, k=args.k)

    generation_res = None
    if not args.retrieval_only:
        print(f"\nRunning generation evaluation on {len(dataset)} queries...")
        generation_res = evaluate_generation(dataset, use_llm_judge=args.llm_judge)

    report = {"retrieval": retrieval_res, "generation": generation_res}
    JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report)

    print("\n" + "=" * 72)
    print(f"RETRIEVAL SUMMARY (k={args.k})")
    print("=" * 72)
    for mode, stats in retrieval_res["summary"].items():
        print(
            f"  {mode:<11}: Hit@{args.k}={stats[f'hit_rate_at_{args.k}_pct']}% | "
            f"Recall@{args.k}={stats[f'recall_at_{args.k}_pct']}% | "
            f"MRR={stats['mrr']} | {stats['avg_latency_ms']} ms"
        )
    if generation_res:
        g = generation_res["summary"]
        print("\nGENERATION SUMMARY")
        print(
            f"  Fact Recall={g['avg_fact_recall_pct']}% | Citations={g['citation_rate_pct']}% | "
            f"Avg LLM Latency={g['avg_llm_latency_ms']} ms | Cost=${g['total_cost_usd']:.6f}"
        )
    print(f"\nReports saved to:\n  - {JSON_REPORT_PATH}\n  - {MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
