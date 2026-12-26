"""Verification script comparing raw ChromaDB (dense) vs. BM25 (sparse) retrieval."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

# Allow running directly via `python tests/test_retrievers_raw.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.ingest import COLLECTION_NAME, load_bm25_index, tokenize


def query_chroma(
    query: str,
    model: SentenceTransformer,
    collection: chromadb.Collection,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Query ChromaDB using the local sentence-transformer embedding."""
    q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False).tolist()
    res = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    results: list[dict[str, Any]] = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        results.append(
            {
                "chunk_id": chunk_id,
                "source": meta["source"],
                "score": round(1.0 - float(dist), 4),
                "snippet": doc.replace("\n", " ")[:110],
            }
        )
    return results


def query_bm25(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Query the persisted BM25 index using the shared tokenizer."""
    bm25, chunks = load_bm25_index(settings.bm25_index_path)
    q_tokens = tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [
        {
            "chunk_id": chunks[i]["chunk_id"],
            "source": chunks[i]["source"],
            "score": round(float(scores[i]), 4),
            "snippet": chunks[i]["text"].replace("\n", " ")[:110],
        }
        for i in ranked_indices
    ]


def print_side_by_side(query: str, dense_results: list[dict[str, Any]], bm25_results: list[dict[str, Any]]) -> None:
    """Print top-3 dense and BM25 results side by side for visual inspection."""
    print(f"\n{'=' * 96}")
    print(f"QUERY: {query}")
    print(f"{'=' * 96}")
    print(f"{'Rank':<5} | {'ChromaDB (Dense Cosine)':<43} | {'BM25 (Sparse Exact)':<43}")
    print(f"{'-' * 5}-+-{'-' * 43}-+-{'-' * 43}")

    for idx in range(max(len(dense_results), len(bm25_results))):
        d = dense_results[idx] if idx < len(dense_results) else None
        b = bm25_results[idx] if idx < len(bm25_results) else None
        d_str = f"[{d['score']:.3f}] {d['source']} ({d['chunk_id'][:18]})" if d else "-"
        b_str = f"[{b['score']:.3f}] {b['source']} ({b['chunk_id'][:18]})" if b else "-"
        print(f"#{idx + 1:<4} | {d_str:<43} | {b_str:<43}")
        if d:
            print(f"      |   {d['snippet'][:41]:<41} |   {b['snippet'][:41] if b else '':<41}")


def _get_chroma_and_model() -> tuple[SentenceTransformer, chromadb.Collection]:
    model = SentenceTransformer(settings.embedding_model)
    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    collection = client.get_collection(name=COLLECTION_NAME)
    return model, collection


def test_conceptual_query_returns_remote_work() -> None:
    """Verify dense and BM25 retrieval on a conceptual remote-work query."""
    model, collection = _get_chroma_and_model()
    query = "Can I work from home?"
    dense = query_chroma(query, model, collection, top_k=3)
    bm25 = query_bm25(query, top_k=3)

    assert len(dense) > 0
    assert len(bm25) > 0
    assert all({"chunk_id", "source", "score", "snippet"} <= r.keys() for r in dense)
    if (settings.clean_docs_dir / "remote_work_policy.md").exists():
        assert any(r["source"] == "remote_work_policy.md" for r in dense)


def test_exact_code_query_returns_err_4092() -> None:
    """Verify BM25 surfaces api_error_codes.md when present, or valid ranked results."""
    model, collection = _get_chroma_and_model()
    query = "What does ERR_4092 mean?"
    dense = query_chroma(query, model, collection, top_k=3)
    bm25 = query_bm25(query, top_k=3)

    assert len(dense) > 0
    assert len(bm25) > 0
    assert all({"chunk_id", "source", "score", "snippet"} <= r.keys() for r in bm25)
    if (settings.clean_docs_dir / "api_error_codes.md").exists():
        assert bm25[0]["source"] == "api_error_codes.md"


if __name__ == "__main__":
    model, collection = _get_chroma_and_model()
    for test_query in ["Can I work from home?", "What does ERR_4092 mean?"]:
        dense_res = query_chroma(test_query, model, collection, top_k=3)
        bm25_res = query_bm25(test_query, top_k=3)
        print_side_by_side(test_query, dense_res, bm25_res)
