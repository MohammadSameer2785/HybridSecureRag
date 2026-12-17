"""Document ingestion and dual indexing (ChromaDB dense vectors + BM25)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import settings

COLLECTION_NAME = "documents"
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".csv", ".json", ".log"}
_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric/underscore tokens for BM25."""
    return _TOKEN_PATTERN.findall(text.lower())


def extract_text_from_file(path: Path) -> str:
    """Extract plain text from supported document formats (.md, .txt, .pdf, etc.)."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p).strip()

    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Load all supported documents (.md, .txt, .pdf, etc.) sorted by filename."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    docs: list[tuple[str, str]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            content = extract_text_from_file(path)
            if content:
                docs.append((path.name, content))
    return docs


def load_markdown_docs(docs_dir: Path) -> list[tuple[str, str]]:
    """Backwards-compatible alias for loading documents from ``docs_dir``."""
    return load_documents(docs_dir)


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> list[str]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def _make_chunk_id(source: str, chunk_index: int, corpus_version: str, text: str) -> str:
    """Create a deterministic chunk identifier from metadata and content."""
    digest = hashlib.sha256(f"{corpus_version}:{source}:{chunk_index}:{text}".encode("utf-8")).hexdigest()[:8]
    stem = Path(source).stem
    return f"{stem}_c{chunk_index:03d}_{digest}"


def build_chunks(
    docs: list[tuple[str, str]],
    chunk_size: int,
    chunk_overlap: int,
    corpus_version: str,
) -> list[dict[str, Any]]:
    """Convert loaded documents into chunk dicts with deterministic IDs and metadata."""
    sanitize_fn = None
    if settings.enable_security:
        from src.security import sanitize_text

        sanitize_fn = sanitize_text

    records: list[dict[str, Any]] = []
    for source, content in docs:
        cleaned = sanitize_fn(content) if sanitize_fn else content
        pieces = chunk_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            records.append(
                {
                    "chunk_id": _make_chunk_id(source, idx, corpus_version, piece),
                    "text": piece,
                    "source": source,
                    "corpus_version": corpus_version,
                    "chunk_index": idx,
                }
            )
    return records


def index_chroma(
    chunks: list[dict[str, Any]],
    embedding_model_name: str,
    persist_dir: Path,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Embed chunks locally and persist them into a ChromaDB collection."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))

    # Rebuild collection cleanly so stale chunks from prior runs do not linger.
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if not chunks:
        return 0

    model = SentenceTransformer(embedding_model_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "chunk_id": c["chunk_id"],
                "source": c["source"],
                "corpus_version": c["corpus_version"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ],
    )
    return collection.count()


def index_bm25(
    chunks: list[dict[str, Any]],
    index_path: Path,
    corpus_version: str,
) -> int:
    """Tokenize chunks with the shared tokenizer and save the BM25 corpus/metadata."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]

    # Validate BM25 construction before persisting.
    if tokenized_corpus:
        BM25Okapi(tokenized_corpus)

    payload = {
        "corpus_version": corpus_version,
        "tokenized_corpus": tokenized_corpus,
        "chunks": chunks,
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(chunks)


def load_bm25_index(index_path: Path | None = None) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Load the persisted BM25 corpus and metadata from disk."""
    target = index_path or settings.bm25_index_path
    if not target.exists():
        raise FileNotFoundError(f"BM25 index not found at {target}. Run `python -m src.ingest` first.")

    payload = json.loads(target.read_text(encoding="utf-8"))
    tokenized_corpus: list[list[str]] = payload["tokenized_corpus"]
    chunks: list[dict[str, Any]] = payload["chunks"]
    return BM25Okapi(tokenized_corpus), chunks


def ingest_documents(
    docs_dir: Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    corpus_version: str | None = None,
) -> dict[str, Any]:
    """Run the full ingestion pipeline and return summary counts."""
    target_dir = docs_dir or settings.clean_docs_dir
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    version = corpus_version or settings.corpus_version

    docs = load_documents(target_dir)
    chunks = build_chunks(docs, chunk_size=size, chunk_overlap=overlap, corpus_version=version)

    chroma_count = index_chroma(
        chunks=chunks,
        embedding_model_name=settings.embedding_model,
        persist_dir=settings.chroma_persist_dir,
        collection_name=COLLECTION_NAME,
    )
    bm25_count = index_bm25(
        chunks=chunks,
        index_path=settings.bm25_index_path,
        corpus_version=version,
    )

    return {
        "docs_loaded": len(docs),
        "chunks_created": len(chunks),
        "chroma_count": chroma_count,
        "bm25_count": bm25_count,
        "corpus_version": version,
    }


def main() -> None:
    """CLI entrypoint for building both ChromaDB and BM25 indexes."""
    parser = argparse.ArgumentParser(description="Ingest markdown docs into ChromaDB and BM25.")
    parser.add_argument("--docs-dir", type=Path, default=settings.clean_docs_dir)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--corpus-version", type=str, default=settings.corpus_version)
    args = parser.parse_args()

    summary = ingest_documents(
        docs_dir=args.docs_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        corpus_version=args.corpus_version,
    )
    print(
        f"Ingestion complete (version={summary['corpus_version']}): "
        f"docs={summary['docs_loaded']}, "
        f"chunks={summary['chunks_created']}, "
        f"chroma_count={summary['chroma_count']}, "
        f"bm25_count={summary['bm25_count']}"
    )


if __name__ == "__main__":
    main()
