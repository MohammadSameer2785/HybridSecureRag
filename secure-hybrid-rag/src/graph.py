"""LangGraph StateGraph with two-tier semantic cache, parallel hybrid retrieval, and telemetry."""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.cache import get_cache_manager
from src.config import settings
from src.llm import generate_rag_answer
from src.retrievers import (
    bm25_search,
    reciprocal_rank_fusion,
    rerank_docs,
    vector_search,
)
from src.security import check_query_guard, scan_chunks, validate_output


class RAGState(TypedDict, total=False):
    """Serializable LangGraph state passed between pipeline nodes."""

    query: str
    request_start_ts: float
    vector_docs: list[dict[str, Any]]
    bm25_docs: list[dict[str, Any]]
    fused_docs: list[dict[str, Any]]
    answer: str
    retrieval_ms: float
    input_tokens: int
    output_tokens: int
    latency_ms: float
    total_latency_ms: float
    estimated_cost_usd: float

    # Two-tier cache fields
    cache_hit: bool
    cache_tier: str
    cache_score: float
    tokens_saved: int
    cost_saved_usd: float

    # Security guardrail fields
    flagged_chunks: list[dict[str, Any]]
    security_flagged: bool
    security_blocked: bool
    security_reasons: list[str]
    extra_system_instruction: str | None


def query_guard_node(state: RAGState) -> dict[str, Any]:
    """Layer 0: Block restricted/confidential queries before cache lookup or retrieval."""
    start_ts = state.get("request_start_ts") or time.perf_counter()
    blocked, refusal_msg, reasons = check_query_guard(state["query"])
    if blocked:
        return {
            "request_start_ts": start_ts,
            "answer": refusal_msg,
            "fused_docs": [],
            "cache_hit": False,
            "cache_tier": "BLOCKED",
            "cache_score": 0.0,
            "retrieval_ms": 0.0,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tokens_saved": 0,
            "cost_saved_usd": 0.0,
            "security_flagged": True,
            "security_blocked": True,
            "security_reasons": reasons,
        }
    return {"request_start_ts": start_ts}


def route_after_query_guard(state: RAGState) -> str:
    """Short-circuit blocked queries straight to telemetry logging."""
    if state.get("security_blocked"):
        return "log_metrics"
    return "cache_lookup"


def cache_lookup_node(state: RAGState) -> dict[str, Any]:
    """Check L1 exact hash and L2 semantic vector cache before retrieval."""
    start_ts = state.get("request_start_ts") or time.perf_counter()
    cache = get_cache_manager()
    hit = cache.lookup(state["query"], threshold=settings.cache_similarity_threshold)

    if hit is not None:
        return {
            "request_start_ts": start_ts,
            "cache_hit": True,
            "cache_tier": hit.tier,
            "cache_score": hit.similarity_score,
            "answer": hit.answer,
            "fused_docs": hit.sources,
            "retrieval_ms": 0.0,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tokens_saved": hit.tokens_saved,
            "cost_saved_usd": hit.cost_saved_usd,
        }

    return {
        "request_start_ts": start_ts,
        "cache_hit": False,
        "cache_tier": "MISS",
        "cache_score": 0.0,
        "tokens_saved": 0,
        "cost_saved_usd": 0.0,
    }


def route_after_cache(state: RAGState) -> str | list[str]:
    """Route cache hits directly to telemetry; fan out misses to parallel retrievers."""
    if state.get("cache_hit"):
        return "log_metrics"
    return ["retrieve_vector", "retrieve_bm25"]


def retrieve_vector_node(state: RAGState) -> dict[str, Any]:
    """Run dense vector search against ChromaDB."""
    docs = vector_search(state["query"], k=settings.retriever_k)
    return {"vector_docs": docs}


def retrieve_bm25_node(state: RAGState) -> dict[str, Any]:
    """Run sparse BM25 search against the persisted tokenized corpus."""
    if not settings.enable_hybrid_search:
        return {"bm25_docs": []}
    docs = bm25_search(state["query"], k=settings.retriever_k)
    return {"bm25_docs": docs}


def fuse_rrf_node(state: RAGState) -> dict[str, Any]:
    """Fuse dense and sparse results via RRF (and optional cross-encoder rerank)."""
    fused = reciprocal_rank_fusion(
        vector_docs=state.get("vector_docs", []),
        bm25_docs=state.get("bm25_docs", []),
        k=settings.rrf_k,
        top_n=settings.top_k,
    )
    if settings.enable_reranker:
        fused = rerank_docs(state["query"], fused, top_n=settings.top_k)

    start_ts = state.get("request_start_ts")
    retrieval_ms = round((time.perf_counter() - start_ts) * 1000, 2) if start_ts else 0.0
    return {"fused_docs": fused, "retrieval_ms": retrieval_ms}


def security_scan_node(state: RAGState) -> dict[str, Any]:
    """Layer 2: Scan fused chunks and quarantine suspected prompt injections."""
    safe_docs, flagged = scan_chunks(state.get("fused_docs", []))
    reasons = [
        reason
        for chunk in flagged
        for reason in chunk.get("security_reasons", [])
    ]
    return {
        "fused_docs": safe_docs,
        "flagged_chunks": flagged,
        "security_flagged": len(flagged) > 0,
        "security_reasons": reasons,
    }


def generate_node(state: RAGState) -> dict[str, Any]:
    """Generate a grounded answer from the fused context documents."""
    llm_res = generate_rag_answer(
        query=state["query"],
        context_docs=state.get("fused_docs", []),
        extra_system_instruction=state.get("extra_system_instruction"),
    )
    return {
        "answer": llm_res.answer,
        "input_tokens": llm_res.input_tokens,
        "output_tokens": llm_res.output_tokens,
        "latency_ms": llm_res.latency_ms,
        "estimated_cost_usd": llm_res.estimated_cost_usd,
    }


def output_guardrail_node(state: RAGState) -> dict[str, Any]:
    """Layer 4: Block responses leaking canaries, exfil URLs, or hijack markers."""
    blocked, safe_answer, out_reasons = validate_output(state.get("answer", ""))
    existing_reasons = list(state.get("security_reasons", []))
    return {
        "answer": safe_answer,
        "security_blocked": blocked,
        "security_flagged": bool(state.get("security_flagged", False) or blocked),
        "security_reasons": existing_reasons + out_reasons,
    }


def cache_write_node(state: RAGState) -> dict[str, Any]:
    """Store newly generated answer only when no security flags or blocks occurred."""
    is_tainted = (
        state.get("security_blocked", False)
        or state.get("security_flagged", False)
        or len(state.get("flagged_chunks", [])) > 0
    )
    if not is_tainted:
        cache = get_cache_manager()
        cache.store(
            query=state["query"],
            answer=state.get("answer", ""),
            sources=state.get("fused_docs", []),
            input_tokens=state.get("input_tokens", 0),
            output_tokens=state.get("output_tokens", 0),
            estimated_cost_usd=state.get("estimated_cost_usd", 0.0),
        )
    return {}


def log_metrics_node(state: RAGState) -> dict[str, Any]:
    """Log request latency, cache tier, token usage, and savings to SQLite."""
    start_ts = state.get("request_start_ts")
    total_ms = round((time.perf_counter() - start_ts) * 1000, 2) if start_ts else 0.0

    cache = get_cache_manager()
    cache.log_request(
        query=state["query"],
        cache_tier=state.get("cache_tier", "MISS"),
        similarity_score=state.get("cache_score", 0.0),
        total_latency_ms=total_ms,
        retrieval_ms=state.get("retrieval_ms", 0.0),
        llm_ms=state.get("latency_ms", 0.0),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        estimated_cost_usd=state.get("estimated_cost_usd", 0.0),
        tokens_saved=state.get("tokens_saved", 0),
        cost_saved_usd=state.get("cost_saved_usd", 0.0),
        security_blocked=bool(state.get("security_blocked", False)),
    )
    return {"total_latency_ms": total_ms}


def build_graph():
    """Compile the hybrid RAG + two-tier semantic cache + security LangGraph StateGraph."""
    builder = StateGraph(RAGState)

    builder.add_node("query_guard", query_guard_node)
    builder.add_node("cache_lookup", cache_lookup_node)
    builder.add_node("retrieve_vector", retrieve_vector_node)
    builder.add_node("retrieve_bm25", retrieve_bm25_node)
    builder.add_node("fuse_rrf", fuse_rrf_node)
    builder.add_node("security_scan", security_scan_node)
    builder.add_node("generate", generate_node)
    builder.add_node("output_guardrail", output_guardrail_node)
    builder.add_node("cache_write", cache_write_node)
    builder.add_node("log_metrics", log_metrics_node)

    builder.add_edge(START, "query_guard")
    builder.add_conditional_edges(
        "query_guard",
        route_after_query_guard,
        ["cache_lookup", "log_metrics"],
    )
    builder.add_conditional_edges(
        "cache_lookup",
        route_after_cache,
        ["retrieve_vector", "retrieve_bm25", "log_metrics"],
    )
    builder.add_edge("retrieve_vector", "fuse_rrf")
    builder.add_edge("retrieve_bm25", "fuse_rrf")
    builder.add_edge("fuse_rrf", "security_scan")
    builder.add_edge("security_scan", "generate")
    builder.add_edge("generate", "output_guardrail")
    builder.add_edge("output_guardrail", "cache_write")
    builder.add_edge("cache_write", "log_metrics")
    builder.add_edge("log_metrics", END)

    return builder.compile()


rag_graph = build_graph()
