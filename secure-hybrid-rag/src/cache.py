"""Two-tier semantic cache (L1 SQLite exact hash + L2 ChromaDB cosine) and telemetry."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import settings
from src.retrievers import get_registry

SEMANTIC_CACHE_COLLECTION = "semantic_cache"


@dataclass(slots=True)
class CacheLookupResult:
    """Result returned on an L1 or L2 cache hit."""

    tier: str  # "L1_exact" | "L2_semantic"
    similarity_score: float
    answer: str
    sources: list[dict[str, Any]]
    tokens_saved: int
    cost_saved_usd: float


def normalize_query(query: str) -> str:
    """Normalize query text for deterministic L1 hashing and L2 embedding."""
    return " ".join(query.lower().strip().split())


def make_cache_key(normalized_query: str, corpus_version: str) -> str:
    """Build deterministic SHA-256 cache key scoped by corpus_version."""
    raw = f"{normalized_query}|{corpus_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 2)
    weight = rank - low
    val = sorted_values[low] * (1 - weight) + sorted_values[high] * weight
    return round(val, 2)


class SemanticCacheManager:
    """Manages L1 exact cache, L2 semantic cache, and SQLite request telemetry."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.metrics_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exact_cache (
                    cache_key TEXT PRIMARY KEY,
                    normalized_query TEXT NOT NULL,
                    corpus_version TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    ttl_expires_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    cache_tier TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    retrieval_ms REAL NOT NULL,
                    llm_ms REAL NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
                    security_blocked INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def _get_semantic_collection(self):
        """Reuse the shared thread-safe ChromaDB client from RetrieverRegistry."""
        registry = get_registry()
        return registry.chroma_client.get_or_create_collection(
            name=SEMANTIC_CACHE_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def lookup(
        self,
        query: str,
        threshold: float | None = None,
    ) -> CacheLookupResult | None:
        """Check L1 exact cache first, then L2 semantic cache."""
        if not settings.enable_cache:
            return None

        sim_threshold = threshold if threshold is not None else settings.cache_similarity_threshold
        norm_q = normalize_query(query)
        corpus_ver = settings.corpus_version
        cache_key = make_cache_key(norm_q, corpus_ver)
        now = time.time()

        # L1: Exact SHA-256 lookup in SQLite (no embedding or vector search)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT answer, sources, input_tokens, output_tokens, estimated_cost_usd, ttl_expires_at
                FROM exact_cache
                WHERE cache_key = ? AND corpus_version = ?
                """,
                (cache_key, corpus_ver),
            ).fetchone()

        if row is not None and float(row["ttl_expires_at"]) > now:
            return CacheLookupResult(
                tier="L1_exact",
                similarity_score=1.0,
                answer=row["answer"],
                sources=json.loads(row["sources"]),
                tokens_saved=int(row["input_tokens"]) + int(row["output_tokens"]),
                cost_saved_usd=float(row["estimated_cost_usd"]),
            )

        # L2: Semantic cosine similarity lookup in ChromaDB
        collection = self._get_semantic_collection()
        if collection.count() == 0:
            return None

        registry = get_registry()
        q_emb = registry.embedder.encode(
            [norm_q],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        res = collection.query(
            query_embeddings=q_emb,
            n_results=1,
            where={"corpus_version": corpus_ver},
            include=["metadatas", "distances"],
        )

        if not res["ids"] or not res["ids"][0]:
            return None

        meta = res["metadatas"][0][0]
        dist = float(res["distances"][0][0])
        similarity = round(1.0 - dist, 4)
        ttl_expires_at = float(meta.get("ttl_expires_at", 0.0))

        if similarity >= sim_threshold and ttl_expires_at > now:
            return CacheLookupResult(
                tier="L2_semantic",
                similarity_score=similarity,
                answer=str(meta["answer"]),
                sources=json.loads(str(meta["sources"])),
                tokens_saved=int(meta.get("input_tokens", 0)) + int(meta.get("output_tokens", 0)),
                cost_saved_usd=float(meta.get("estimated_cost_usd", 0.0)),
            )

        return None

    def store(
        self,
        query: str,
        answer: str,
        sources: list[dict[str, Any]],
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Persist query answer and metadata to both L1 (SQLite) and L2 (ChromaDB)."""
        if not settings.enable_cache:
            return

        norm_q = normalize_query(query)
        corpus_ver = settings.corpus_version
        cache_key = make_cache_key(norm_q, corpus_ver)
        now = time.time()
        ttl_expires_at = now + settings.cache_ttl_seconds
        sources_json = json.dumps(sources)

        # Store in L1 SQLite
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exact_cache (
                    cache_key, normalized_query, corpus_version, answer, sources,
                    input_tokens, output_tokens, estimated_cost_usd, created_at, ttl_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    answer = excluded.answer,
                    sources = excluded.sources,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    created_at = excluded.created_at,
                    ttl_expires_at = excluded.ttl_expires_at
                """,
                (
                    cache_key,
                    norm_q,
                    corpus_ver,
                    answer,
                    sources_json,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    now,
                    ttl_expires_at,
                ),
            )

        # Store in L2 ChromaDB
        registry = get_registry()
        q_emb = registry.embedder.encode(
            [norm_q],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection = self._get_semantic_collection()
        collection.upsert(
            ids=[cache_key],
            embeddings=q_emb,
            documents=[norm_q],
            metadatas=[
                {
                    "cache_key": cache_key,
                    "corpus_version": corpus_ver,
                    "ttl_expires_at": ttl_expires_at,
                    "answer": answer,
                    "sources": sources_json,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "estimated_cost_usd": estimated_cost_usd,
                }
            ],
        )

    def log_request(
        self,
        query: str,
        cache_tier: str,
        similarity_score: float,
        total_latency_ms: float,
        retrieval_ms: float,
        llm_ms: float,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        tokens_saved: int = 0,
        cost_saved_usd: float = 0.0,
        security_blocked: bool = False,
    ) -> None:
        """Record per-request telemetry in SQLite."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_metrics (
                    timestamp, query, cache_tier, similarity_score,
                    total_latency_ms, retrieval_ms, llm_ms,
                    input_tokens, output_tokens, estimated_cost_usd,
                    tokens_saved, cost_saved_usd, security_blocked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    query,
                    cache_tier,
                    similarity_score,
                    total_latency_ms,
                    retrieval_ms,
                    llm_ms,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    tokens_saved,
                    cost_saved_usd,
                    1 if security_blocked else 0,
                ),
            )

    def get_metrics_summary(self) -> dict[str, Any]:
        """Compute hit rates, P50/P95 latencies, tokens saved, and cost savings."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT cache_tier, total_latency_ms, tokens_saved, cost_saved_usd
                FROM request_metrics
                """
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "l1_hits": 0,
                "l2_hits": 0,
                "misses": 0,
                "overall_hit_rate_pct": 0.0,
                "l1_hit_rate_pct": 0.0,
                "l2_hit_rate_pct": 0.0,
                "hit_latency_p50_ms": 0.0,
                "hit_latency_p95_ms": 0.0,
                "miss_latency_p50_ms": 0.0,
                "miss_latency_p95_ms": 0.0,
                "total_tokens_saved": 0,
                "net_cost_savings_usd": 0.0,
            }

        l1_hits = sum(1 for r in rows if r["cache_tier"] == "L1_exact")
        l2_hits = sum(1 for r in rows if r["cache_tier"] == "L2_semantic")
        misses = sum(1 for r in rows if r["cache_tier"] == "MISS")
        hit_latencies = sorted(
            float(r["total_latency_ms"])
            for r in rows
            if r["cache_tier"] in ("L1_exact", "L2_semantic")
        )
        miss_latencies = sorted(
            float(r["total_latency_ms"]) for r in rows if r["cache_tier"] == "MISS"
        )
        tokens_saved = sum(int(r["tokens_saved"]) for r in rows)
        cost_saved = round(sum(float(r["cost_saved_usd"]) for r in rows), 6)

        return {
            "total_requests": total,
            "l1_hits": l1_hits,
            "l2_hits": l2_hits,
            "misses": misses,
            "overall_hit_rate_pct": round(((l1_hits + l2_hits) / total) * 100, 2),
            "l1_hit_rate_pct": round((l1_hits / total) * 100, 2),
            "l2_hit_rate_pct": round((l2_hits / total) * 100, 2),
            "hit_latency_p50_ms": _percentile(hit_latencies, 50),
            "hit_latency_p95_ms": _percentile(hit_latencies, 95),
            "miss_latency_p50_ms": _percentile(miss_latencies, 50),
            "miss_latency_p95_ms": _percentile(miss_latencies, 95),
            "total_tokens_saved": tokens_saved,
            "net_cost_savings_usd": cost_saved,
        }


_cache_lock = threading.Lock()
_cache_instance: SemanticCacheManager | None = None


def get_cache_manager() -> SemanticCacheManager:
    """Return a thread-safe singleton SemanticCacheManager instance."""
    global _cache_instance
    if _cache_instance is None:
        with _cache_lock:
            if _cache_instance is None:
                _cache_instance = SemanticCacheManager()
    return _cache_instance
