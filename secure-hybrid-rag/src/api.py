"""FastAPI backend for Secure Hybrid RAG (document upload, ingestion, query, and telemetry)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import src.retrievers as retrievers_mod
from src.cache import SEMANTIC_CACHE_COLLECTION, get_cache_manager
from src.config import settings
from src.graph import rag_graph
from src.ingest import SUPPORTED_EXTENSIONS, ingest_documents

app = FastAPI(
    title="Secure Hybrid RAG API",
    version="1.0.0",
    description="FastAPI backend for Hybrid RRF Retrieval, Semantic Cache, and Prompt Injection Defenses.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline_lock = threading.Lock()


class QueryRequest(BaseModel):
    """Payload for querying the RAG pipeline."""

    query: str = Field(..., min_length=1, max_length=2000)
    enable_security: bool | None = None
    enable_cache: bool | None = None
    enable_hybrid_search: bool | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


def _refresh_registry() -> int:
    """Reset the retriever singleton so newly indexed chunks are loaded."""
    retrievers_mod._registry_instance = None
    try:
        reg = retrievers_mod.get_registry()
        return reg.collection.count()
    except Exception:
        return 0


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service status, active feature flags, and index count."""
    chunk_count = 0
    try:
        chunk_count = retrievers_mod.get_registry().collection.count()
    except Exception:
        chunk_count = 0

    return {
        "status": "ok",
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "corpus_version": settings.corpus_version,
        "indexed_chunks": chunk_count,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "flags": {
            "enable_security": settings.enable_security,
            "enable_cache": settings.enable_cache,
            "enable_hybrid_search": settings.enable_hybrid_search,
            "enable_reranker": settings.enable_reranker,
        },
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    """List documents currently stored in data/clean_docs/."""
    docs_dir = settings.clean_docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)

    files: list[dict[str, Any]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stat = path.stat()
            files.append(
                {
                    "filename": path.name,
                    "extension": path.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "modified_at": stat.st_mtime,
                }
            )

    chunk_count = 0
    try:
        chunk_count = retrievers_mod.get_registry().collection.count()
    except Exception:
        pass

    return {"documents": files, "total_files": len(files), "indexed_chunks": chunk_count}


@app.post("/api/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    auto_ingest: bool = Form(True),
) -> dict[str, Any]:
    """Upload .pdf, .txt, .md, .csv, .json, or .log files and optionally re-index."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    docs_dir = settings.clean_docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    for upload in files:
        raw_name = Path(upload.filename or "").name
        if not raw_name:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        ext = Path(raw_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{raw_name}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        content = await upload.read()
        target = docs_dir / raw_name
        target.write_bytes(content)
        saved_files.append(raw_name)

    ingestion_summary = None
    if auto_ingest:
        with _pipeline_lock:
            ingestion_summary = ingest_documents(docs_dir=docs_dir)
            _refresh_registry()

    return {
        "uploaded": saved_files,
        "auto_ingested": auto_ingest,
        "ingestion": ingestion_summary,
    }


@app.delete("/api/documents/{filename}")
def delete_document(filename: str, auto_ingest: bool = True) -> dict[str, Any]:
    """Delete a document from data/clean_docs/ and optionally re-index."""
    safe_name = Path(filename).name
    target = settings.clean_docs_dir / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    target.unlink()

    ingestion_summary = None
    if auto_ingest:
        with _pipeline_lock:
            ingestion_summary = ingest_documents(docs_dir=settings.clean_docs_dir)
            _refresh_registry()

    return {"deleted": safe_name, "ingestion": ingestion_summary}


@app.post("/api/ingest")
def trigger_ingest() -> dict[str, Any]:
    """Re-ingest all documents in data/clean_docs/ into ChromaDB and BM25."""
    with _pipeline_lock:
        summary = ingest_documents(docs_dir=settings.clean_docs_dir)
        _refresh_registry()
    return summary


@app.post("/api/query")
def query_rag(req: QueryRequest) -> dict[str, Any]:
    """Execute a query through the LangGraph Hybrid RAG + Cache + Security pipeline."""
    with _pipeline_lock:
        prev_sec = settings.enable_security
        prev_cache = settings.enable_cache
        prev_hybrid = settings.enable_hybrid_search
        prev_top_k = settings.top_k

        try:
            if req.enable_security is not None:
                settings.enable_security = req.enable_security
            if req.enable_cache is not None:
                settings.enable_cache = req.enable_cache
            if req.enable_hybrid_search is not None:
                settings.enable_hybrid_search = req.enable_hybrid_search
            if req.top_k is not None:
                settings.top_k = req.top_k

            result = rag_graph.invoke(
                {
                    "query": req.query.strip(),
                    "request_start_ts": time.perf_counter(),
                    "security_flagged": False,
                    "security_blocked": False,
                    "security_reasons": [],
                }
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            settings.enable_security = prev_sec
            settings.enable_cache = prev_cache
            settings.enable_hybrid_search = prev_hybrid
            settings.top_k = prev_top_k

    return {
        "query": result.get("query", req.query),
        "answer": result.get("answer", ""),
        "cache_hit": bool(result.get("cache_hit", False)),
        "cache_tier": result.get("cache_tier", "MISS"),
        "cache_score": result.get("cache_score", 0.0),
        "retrieval_ms": result.get("retrieval_ms", 0.0),
        "llm_ms": result.get("latency_ms", 0.0),
        "total_latency_ms": result.get("total_latency_ms", 0.0),
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
        "estimated_cost_usd": result.get("estimated_cost_usd", 0.0),
        "tokens_saved": result.get("tokens_saved", 0),
        "cost_saved_usd": result.get("cost_saved_usd", 0.0),
        "security_flagged": bool(result.get("security_flagged", False)),
        "security_blocked": bool(result.get("security_blocked", False)),
        "security_reasons": result.get("security_reasons", []),
        "flagged_chunks_count": len(result.get("flagged_chunks", [])),
        "fused_docs": result.get("fused_docs", []),
    }


@app.get("/api/metrics")
def get_metrics(limit: int = 15) -> dict[str, Any]:
    """Return cumulative cache/latency/savings summary and recent request history."""
    mgr = get_cache_manager()
    summary = mgr.get_metrics_summary()

    with mgr._lock, mgr._connect() as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, query, cache_tier, similarity_score,
                   total_latency_ms, retrieval_ms, llm_ms,
                   input_tokens, output_tokens, estimated_cost_usd,
                   tokens_saved, cost_saved_usd, security_blocked
            FROM request_metrics
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    recent = [dict(r) for r in rows]
    return {"summary": summary, "recent": recent}


@app.post("/api/cache/clear")
def clear_cache() -> dict[str, Any]:
    """Clear L1 exact_cache and L2 semantic_cache entries."""
    l1_cleared = 0
    l2_cleared = 0
    with _pipeline_lock:
        mgr = get_cache_manager()
        with mgr._lock, mgr._connect() as conn:
            cur = conn.execute("DELETE FROM exact_cache")
            l1_cleared = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

        try:
            reg = retrievers_mod.get_registry()
            col = reg.chroma_client.get_collection(SEMANTIC_CACHE_COLLECTION)
            l2_cleared = col.count()
            reg.chroma_client.delete_collection(SEMANTIC_CACHE_COLLECTION)
        except Exception:
            pass

    return {"status": "cleared", "l1_cleared": l1_cleared, "l2_cleared": l2_cleared}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
