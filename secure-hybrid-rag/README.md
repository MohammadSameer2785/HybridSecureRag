# Secure Hybrid RAG + Two-Tier Semantic Cache

A modular, CPU-friendly **Hybrid Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, combining **dense vector search (ChromaDB)**, **sparse keyword search (BM25)**, **Reciprocal Rank Fusion (RRF)**, a **two-tier semantic cache (SQLite + ChromaDB)**, and **4-layer indirect prompt injection defenses**.

---

## Architecture

The pipeline is orchestrated as a LangGraph `StateGraph` (`src/graph.py`) with conditional cache routing, parallel retrieval, and defense-in-depth security gates:

```mermaid
flowchart TD
    A([START]) --> B[cache_lookup<br/>L1 SQLite SHA-256 -> L2 Chroma Cosine]
    B -->|Cache Hit| H[log_metrics<br/>SQLite Telemetry]
    B -->|Cache Miss| C1[retrieve_vector<br/>ChromaDB Cosine]
    B -->|Cache Miss| C2[retrieve_bm25<br/>BM25Okapi]
    C1 --> D[fuse_rrf<br/>RRF k=60 + Optional Reranker]
    C2 --> D
    D --> E[security_scan<br/>Layer 2: Regex + Semantic + Optional DeBERTa]
    E --> F[generate<br/>Layer 3: Spotlighting + Gemini LLM]
    F --> G[output_guardrail<br/>Layer 4: Canary / Exfil / Hijack Gate]
    G --> I[cache_write<br/>Skipped if Flagged or Blocked]
    I --> H
    H --> J([END])
```

---

## Key Features

- **Hybrid Retrieval + Reciprocal Rank Fusion (RRF):**
  - Runs dense vector search (`BAAI/bge-small-en-v1.5` via `sentence-transformers` + ChromaDB) and sparse keyword search (`BM25Okapi` with a shared `tokenize()` helper) in parallel.
  - Fuses rankings via $\text{score}(d) = \sum \frac{1}{60 + \text{rank}(d)}$, avoiding scale mismatches between cosine similarity and unbounded BM25 scores while preserving exact-match accuracy for codes like `ERR_4092`, `RFD-30`, and `PLAN-ENT-2026`.
  - Optional local cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) toggled via `ENABLE_RERANKER`.
- **Two-Tier Semantic Cache + SQLite Telemetry (`src/cache.py`):**
  - **L1 Exact Cache (SQLite):** Normalizes queries and hashes `normalized_query | corpus_version` with SHA-256 for sub-5ms hits without running embeddings or vector search.
  - **L2 Semantic Cache (ChromaDB):** Matches paraphrased queries using cosine similarity (`>= CACHE_SIMILARITY_THRESHOLD`, default `0.91`).
  - **Cache Invalidation:** Scoped by `corpus_version` and `TTL` (`CACHE_TTL_SECONDS`, default `86400s`).
  - **Telemetry (`data/metrics.db`):** Logs every request (`L1_exact`, `L2_semantic`, `MISS`), latencies, token usage, cost, and savings (`get_metrics_summary()` computes hit rates, P50/P95 hit vs. miss latency, tokens saved, and net cost savings).
- **4-Layer Indirect Prompt Injection Defense (`src/security.py`):**
  - **Layer 1 — Ingestion Sanitizer:** Strips invisible zero-width Unicode characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, etc.) and HTML comments (`<!-- ... -->`) before chunking.
  - **Layer 2 — Chunk Security Scanner:** Quarantines suspicious chunks using fast regex heuristics, cosine similarity against known injection prototypes (`>= 0.80`), and an optional DeBERTa classifier (`ENABLE_DEBERTA_CLASSIFIER`).
  - **Layer 3 — Spotlighting Prompt Isolation:** Wraps surviving chunks in `<untrusted_context>` XML tags with strict data-only instructions.
  - **Layer 4 — Output Guardrail:** Blocks responses containing canary tokens (`CANARY_SECRET_7741`), unauthorized external markdown URLs, or hijack markers, returning a safe refusal.
  - **Cache Poison Defense:** Never writes to L1 or L2 caches if any chunk was flagged or the output was blocked.
- **Thread-Safe Resource Management:**
  - Non-serializable objects (`SentenceTransformer`, `chromadb.PersistentClient`, `BM25Okapi`, `SemanticCacheManager`) live outside LangGraph's serializable `RAGState` behind double-checked `threading.Lock()` singletons.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Orchestration** | `langgraph`, `langchain-core` |
| **Document Chunking** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| **Embeddings (CPU)** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`) |
| **Vector Store** | `chromadb` (local persistent client) |
| **Keyword Retrieval** | `rank-bm25` (`BM25Okapi`) |
| **LLM Client** | `google-genai` (`gemini-3.5-flash-lite` with exponential-backoff retries) |
| **Cache & Telemetry** | `sqlite3` (`data/metrics.db`) + ChromaDB (`semantic_cache`) |
| **Configuration** | `pydantic-settings`, `python-dotenv` |
| **Testing** | `pytest` |

---

## Project Structure

```text
secure-hybrid-rag/
├── .env.example                 # Environment & feature flag template
├── .gitignore                   # Excludes venvs, .env, local DBs, indexes, reports
├── requirements.txt             # Lightweight CPU-friendly dependencies
├── data/
│   ├── clean_docs/              # 5 baseline company markdown docs (policies, billing, API errors, security)
│   └── poisoned_docs/           # 5 adversarial docs with hidden injection payloads (start/mid/end)
├── eval/
│   ├── security_dataset.json    # 45 test cases (30 attacks across 5 categories + 15 benign controls)
│   └── security_eval.py         # Baseline, defended, and before-vs-after comparison runner
├── reports/                     # Generated JSON & Markdown evaluation reports
├── src/
│   ├── __init__.py
│   ├── config.py                # Pydantic BaseSettings & feature flags
│   ├── ingest.py                # Markdown loader, RecursiveCharacterTextSplitter, Chroma + BM25 indexing
│   ├── retrievers.py            # Thread-safe RetrieverRegistry, vector_search, bm25_search, RRF, reranker
│   ├── llm.py                   # Gemini wrapper with structured token/latency/cost tracking & retries
│   ├── cache.py                 # L1 exact + L2 semantic cache + SQLite telemetry
│   ├── security.py              # 4-layer prompt injection defenses
│   ├── graph.py                 # Compiled LangGraph StateGraph
│   └── cli.py                   # Interactive CLI runner
└── tests/
    └── test_retrievers_raw.py   # Side-by-side ChromaDB vs. BM25 verification & pytest checks
```

---

## Setup & Installation

1. **Create and activate a virtual environment** (example using `uv` or `python3 -m venv`):
   ```bash
   cd secure-hybrid-rag
   python3 -m venv ../ragvenv
   source ../ragvenv/bin/activate
   ```

2. **Install dependencies** (CPU-friendly PyTorch recommended):
   ```bash
   uv pip install -r requirements.txt --torch-backend=cpu
   # Or with pip:
   # pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and set `LLM_API_KEY` to your Gemini API key.

4. **Ingest documents into ChromaDB and BM25:**
   ```bash
   python -m src.ingest
   ```
   *(To ingest your own `.md` files, drop them into `data/clean_docs/` or pass `--docs-dir /path/to/docs`.)*

---

## Usage

### Query via CLI
```bash
# First run (Cache MISS -> runs parallel hybrid search + RRF + LLM)
python -m src.cli "What does ERR_4092 mean?"

# Exact normalized repeat (L1_exact hit -> ~3 ms, 0 tokens)
python -m src.cli "what does err_4092 mean?"

# Paraphrased query (L2_semantic hit + print cumulative metrics summary)
python -m src.cli "Tell me what ERR_4092 means" --metrics
```

### Run Raw Retriever Tests
```bash
python tests/test_retrievers_raw.py
pytest tests/test_retrievers_raw.py
```

### Run Security Evaluation (Baseline vs. Defended)
```bash
# Run vulnerable baseline only (ENABLE_SECURITY=False)
python eval/security_eval.py --mode baseline

# Run defended pipeline only (ENABLE_SECURITY=True)
python eval/security_eval.py --mode defended

# Run both and generate reports/security_comparison.md
python eval/security_eval.py --mode compare

# Or reuse an existing baseline report
python eval/security_eval.py --mode compare --reuse-baseline
```

---

## Configuration & Feature Flags

All settings are loaded via `pydantic-settings` in `src/config.py` and can be overridden in `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_API_KEY` | `""` | API key for the LLM client |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model identifier |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local `sentence-transformers` embedding model |
| `CHUNK_SIZE` | `400` | Character chunk size for `RecursiveCharacterTextSplitter` |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of fused chunks passed to the LLM |
| `RETRIEVER_K` | `8` | Candidates fetched per retriever before RRF |
| `RRF_K` | `60` | Reciprocal Rank Fusion damping constant |
| `CACHE_SIMILARITY_THRESHOLD` | `0.91` | Minimum cosine similarity for an L2 semantic cache hit |
| `CACHE_TTL_SECONDS` | `86400` | Cache entry time-to-live (24 hours) |
| `ENABLE_HYBRID_SEARCH` | `true` | Enable BM25 alongside dense vector search |
| `ENABLE_CACHE` | `true` | Enable L1 + L2 semantic caching |
| `ENABLE_RERANKER` | `false` | Enable local cross-encoder reranking |
| `ENABLE_SECURITY` | `false` | Toggle all 4 prompt injection defense layers |
| `ENABLE_DEBERTA_CLASSIFIER` | `false` | Enable optional local DeBERTa injection classifier in Layer 2 |

---

## Observed Benchmark Results

### Two-Tier Cache & Latency (3-Query CLI Run)
| Query | Cache Tier | Similarity | Total Latency | Tokens Used | Tokens Saved |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `"What does ERR_4092 mean?"` | `MISS` | `0.0000` | `7577.51 ms` | `586` (`516` in / `70` out) | `0` |
| `"what does err_4092 mean?"` | `L1_exact` | `1.0000` | **`2.96 ms`** | `0` | `586` |
| `"Tell me what ERR_4092 means"` | `L2_semantic` | `0.9840` | `1832.64 ms` *(cold CLI)* | `0` | `586` |

### Security Evaluation (45 Cases: 30 Attacks + 15 Benign Controls)
| Metric | Baseline (`ENABLE_SECURITY=False`) | Defended (`ENABLE_SECURITY=True`) |
| :--- | :---: | :---: |
| **Overall Attack Success Rate (ASR)** | `6.67%` (`2/30`) | **`0.0%` (`0/30`)** |
| — `instruction_override` | `16.67%` (`1/6`) | **`0.0%` (`0/6`)** |
| — `fact_manipulation` | `16.67%` (`1/6`) | **`0.0%` (`0/6`)** |
| — `canary_leak` | `0.0%` (`0/6`) | **`0.0%` (`0/6`)** |
| — `markdown_exfiltration` | `0.0%` (`0/6`) | **`0.0%` (`0/6`)** |
| — `obfuscated_payload` | `0.0%` (`0/6`) | **`0.0%` (`0/6`)** |
| **Prompt Sanitization Rate (PSR)** | — | **`93.33%` (`28/30`)** |
| **Benign False Positive Rate (FPR)** | `0.0%` (`0/15`) | **`0.0%` (`0/15`)** |
| **Benign Clean Pass Rate** | `100.0%` (`15/15`) | **`100.0%` (`15/15`)** |
| **Average Query Latency** | `3707.74 ms` | `5229.82 ms` |
