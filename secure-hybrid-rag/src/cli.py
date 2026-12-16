"""CLI runner for inspecting hybrid RRF retrieval, cache hits, latency, and token usage."""

from __future__ import annotations

import argparse
import time

from src.cache import get_cache_manager
from src.graph import rag_graph


def main() -> None:
    """Run a single query through the compiled LangGraph RAG pipeline."""
    parser = argparse.ArgumentParser(description="Query the Secure Hybrid RAG pipeline.")
    parser.add_argument("query", type=str, help="User question to answer.")
    parser.add_argument("--metrics", action="store_true", help="Print cumulative cache metrics summary.")
    args = parser.parse_args()

    total_start = time.perf_counter()
    result = rag_graph.invoke(
        {
            "query": args.query,
            "request_start_ts": total_start,
            "security_flagged": False,
            "security_reasons": [],
        }
    )

    print(f"\nQuery: {args.query}")
    print(f"Cache: tier={result.get('cache_tier', 'MISS')} | similarity={result.get('cache_score', 0.0):.4f}")
    print("=" * 80)
    print("Retrieved & Fused Context (RRF):")
    for doc in result.get("fused_docs", []):
        v_rank = doc.get("vector_rank") or "-"
        b_rank = doc.get("bm25_rank") or "-"
        snippet = doc["text"].replace("\n", " ")[:95]
        print(
            f"  #{doc.get('rrf_rank', '-')} [rrf={doc.get('rrf_score', 0.0):.5f} | vec={v_rank} | bm25={b_rank}] "
            f"{doc['source']} ({doc['chunk_id']})"
        )
        print(f"     {snippet}...")

    print("\nAnswer:")
    print("-" * 80)
    print(result.get("answer", ""))
    print("-" * 80)
    print(
        f"Metrics: retrieval={result.get('retrieval_ms', 0.0)} ms | "
        f"llm={result.get('latency_ms', 0.0)} ms | "
        f"total={result.get('total_latency_ms', 0.0)} ms | "
        f"tokens(in={result.get('input_tokens', 0)}, out={result.get('output_tokens', 0)}) | "
        f"est_cost=${result.get('estimated_cost_usd', 0.0):.6f} | "
        f"saved(tokens={result.get('tokens_saved', 0)}, cost=${result.get('cost_saved_usd', 0.0):.6f})"
    )

    if args.metrics:
        summary = get_cache_manager().get_metrics_summary()
        print("\nCumulative Cache Metrics Summary:")
        for k, v in summary.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
