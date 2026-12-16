"""Hybrid retrieval (ChromaDB dense + BM25 sparse) and Reciprocal Rank Fusion."""

from __future__ import annotations

import threading
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import settings
from src.ingest import COLLECTION_NAME, load_bm25_index, tokenize


class RetrieverRegistry:
    """Holds non-serializable retriever objects outside LangGraph state."""

    def __init__(self) -> None:
        self.embedder = SentenceTransformer(settings.embedding_model)
        self.chroma_client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)
        self.bm25: BM25Okapi
        self.bm25_chunks: list[dict[str, Any]]
        self.bm25, self.bm25_chunks = load_bm25_index(settings.bm25_index_path)
        self._reranker: CrossEncoder | None = None

    @property
    def reranker(self) -> CrossEncoder:
        """Lazily load the cross-encoder reranker only when enabled."""
        if self._reranker is None:
            self._reranker = CrossEncoder(settings.reranker_model)
        return self._reranker


_registry_lock = threading.Lock()
_registry_instance: RetrieverRegistry | None = None


def get_registry() -> RetrieverRegistry:
    """Return a thread-safe singleton RetrieverRegistry instance."""
    global _registry_instance
    if _registry_instance is None:
        with _registry_lock:
            if _registry_instance is None:
                _registry_instance = RetrieverRegistry()
    return _registry_instance


def vector_search(query: str, k: int = 8) -> list[dict[str, Any]]:
    """Retrieve top-k chunks from ChromaDB using cosine similarity."""
    registry = get_registry()
    query_embedding = registry.embedder.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    raw = registry.collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    results: list[dict[str, Any]] = []
    ids = raw["ids"][0]
    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    dists = raw["distances"][0]

    for rank, (chunk_id, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        results.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": meta["source"],
                "corpus_version": meta.get("corpus_version", settings.corpus_version),
                "chunk_index": meta.get("chunk_index", 0),
                "score": round(1.0 - float(dist), 4),
                "rank": rank,
            }
        )
    return results


def bm25_search(query: str, k: int = 8) -> list[dict[str, Any]]:
    """Retrieve top-k chunks from BM25 using the shared index-time tokenizer."""
    registry = get_registry()
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scores = registry.bm25.get_scores(query_tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:k]

    results: list[dict[str, Any]] = []
    for rank, idx in enumerate(ranked_indices, start=1):
        chunk = registry.bm25_chunks[idx]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "source": chunk["source"],
                "corpus_version": chunk.get("corpus_version", settings.corpus_version),
                "chunk_index": chunk.get("chunk_index", 0),
                "score": round(float(scores[idx]), 4),
                "rank": rank,
            }
        )
    return results


def reciprocal_rank_fusion(
    vector_docs: list[dict[str, Any]],
    bm25_docs: list[dict[str, Any]],
    k: int = 60,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Fuse dense and sparse rankings using RRF: score(d) = sum(1 / (k + rank))."""
    fused: dict[str, dict[str, Any]] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        cid = doc["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                **doc,
                "rrf_score": 0.0,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["vector_rank"] = rank
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, doc in enumerate(bm25_docs, start=1):
        cid = doc["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                **doc,
                "rrf_score": 0.0,
                "vector_rank": None,
                "bm25_rank": None,
            },
        )
        entry["bm25_rank"] = rank
        entry["rrf_score"] += 1.0 / (k + rank)

    ranked = sorted(fused.values(), key=lambda d: d["rrf_score"], reverse=True)[:top_n]
    for rrf_rank, doc in enumerate(ranked, start=1):
        doc["rrf_rank"] = rrf_rank
        doc["rrf_score"] = round(float(doc["rrf_score"]), 6)

    return ranked


def rerank_docs(query: str, docs: list[dict[str, Any]], top_n: int = 5) -> list[dict[str, Any]]:
    """Optionally rerank fused documents with a local cross-encoder."""
    if not docs or not settings.enable_reranker:
        return docs[:top_n]

    registry = get_registry()
    pairs = [(query, d["text"]) for d in docs]
    scores = registry.reranker.predict(pairs)

    reranked = []
    for doc, score in zip(docs, scores):
        updated = dict(doc)
        updated["rerank_score"] = round(float(score), 4)
        reranked.append(updated)

    reranked.sort(key=lambda d: d["rerank_score"], reverse=True)
    return reranked[:top_n]
