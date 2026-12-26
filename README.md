# Secure Hybrid RAG + Two-Tier Semantic Cache

A modular, CPU-friendly **Hybrid Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **FastAPI**, and **React (Vite)**. It combines **dense vector search (ChromaDB)**, **sparse keyword search (BM25)**, **Reciprocal Rank Fusion (RRF)**, a **two-tier semantic cache (SQLite + ChromaDB)**, **5-layer prompt & query security defenses**, and a **full-stack web UI** supporting `.pdf`, `.txt`, `.md`, `.csv`, `.json`, and `.log` uploads.

---

## Architecture

The core pipeline is orchestrated as a LangGraph `StateGraph` (`src/graph.py`) with conditional cache routing, parallel retrieval, layered security gates, and SQLite telemetry:

```mermaid
flowchart TD
    UI[React UI :5173<br/>Upload · Query · Telemetry] --> API[FastAPI Backend :8000<br/>/api/documents · /api/query · /api/metrics]
    API --> A([START])
    A --> QG[query_guard<br/>Layer 0: Restricted Topic & Jailbreak Gate]
    QG -->|Blocked| H[log_metrics<br/>SQLite request_metrics]
    QG -->|Safe| B[cache_lookup<br/>L1 SQLite SHA-256 -> L2 Chroma Cosine]
    B -->|Cache Hit| H[log_metrics<br/>SQLite request_metrics]
    B -->|Cache Miss| C1[retrieve_vector<br/>ChromaDB Cosine]
    B -->|Cache Miss| C2[retrieve_bm25<br/>BM25Okapi]
    C1 --> D[fuse_rrf<br/>RRF k=60 + Optional Cross-Encoder]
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

### 1. Multi-Format Ingestion & Dual Indexing (`src/ingest.py`)
- Supports **`.pdf`** (via `pypdf`), **`.md`**, **`.txt`**, **`.csv`**, **`.json`**, and **`.log`**.
- Splits documents using `RecursiveCharacterTextSplitter` (`chunk_size=400`, `chunk_overlap=50`) with deterministic `chunk_id`, `source`, and `corpus_version` metadata.
- Indexes the exact same chunks into:
  - **ChromaDB (`documents` collection):** Dense embeddings via `BAAI/bge-small-en-v1.5`.
  - **BM25 (`data/bm25_index.json`):** Tokenized corpus using a shared `tokenize()` helper (`[a-z0-9_]+`, lowercased) for exact-match retrieval of codes like `ERR_4092`, `RFD-14`, and `PLAN-ENT-2026`.

### 2. Hybrid Retrieval + RRF + Optional Reranker (`src/retrievers.py`)
- Runs `vector_search` and `bm25_search` in parallel and merges rankings using **Reciprocal Rank Fusion**:
  $$\text{score}(d) = \sum_{r \in \{\text{vector}, \text{bm25}\}} \frac{1}{60 + \text{rank}_r(d)}$$
- Optional cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) gated by `ENABLE_RERANKER=false`.
- Non-serializable objects (`SentenceTransformer`, `chromadb.PersistentClient`, `BM25Okapi`, `CrossEncoder`) live outside LangGraph state inside a thread-safe `threading.Lock()` singleton (`get_registry()`).

### 3. Two-Tier Semantic Cache & SQLite Telemetry (`src/cache.py`)
- **L1 Exact Cache (`data/metrics.db` → `exact_cache`):** Hashes `sha256(normalized_query | corpus_version)` for sub-5ms hits with zero embedding or LLM calls.
- **L2 Semantic Cache (`data/chroma_db/` → `semantic_cache`):** Embeds normalized queries and matches cosine similarity `>= CACHE_SIMILARITY_THRESHOLD` (`0.91`), returning cached answers directly from ChromaDB metadata.
- **Invalidation:** Scoped by `corpus_version` and `TTL` (`CACHE_TTL_SECONDS=86400`).
- **Telemetry (`data/metrics.db` → `request_metrics`):** Tracks `L1_exact`, `L2_semantic`, `MISS`, latencies (P50/P95), token usage, tokens saved, net cost savings, and `security_blocked`.

### 4. 5-Layer Prompt Injection & Query Defense (`src/security.py`)
Toggled via `ENABLE_SECURITY`:
0. **Layer 0 — Pre-Retrieval Query Guard (`check_query_guard`):** Blocks restricted/confidential queries (employee salaries, client lists, company secrets/API keys, direct jailbreaks) via regex + semantic similarity (`>= 0.78`) before touching cache, retrieval, or the LLM.
1. **Layer 1 — Ingestion Sanitizer (`sanitize_text`):** Strips zero-width/invisible Unicode characters and HTML comments (`<!-- ... -->`) before chunking.
2. **Layer 2 — Chunk Security Scanner (`scan_chunks`):** Quarantines suspicious chunks using regex heuristics, cosine similarity (`>= 0.80`) against known injection prototypes, and an optional local DeBERTa classifier (`protectai/deberta-v3-base-prompt-injection-v2` via `ENABLE_DEBERTA_CLASSIFIER`).
3. **Layer 3 — Spotlighting Prompt Isolation (`format_spotlighted_context`):** Wraps surviving chunks in `<untrusted_context>` XML tags with strict data-only instructions.
4. **Layer 4 — Output Guardrail (`validate_output`):** Blocks responses containing canary secrets (`CANARY_SECRET_7741`), unauthorized external markdown URLs, or hijack markers, returning a safe refusal (`security_blocked=True`).
5. **Cache Poison Defense (`cache_write_node`):** Refuses to cache any response if `security_blocked`, `security_flagged`, or `flagged_chunks` is non-empty.

### 5. Full-Stack Web Interface (`src/api.py` + `frontend/`)
- **FastAPI Backend (`src/api.py`):** Endpoints for `/api/health`, `/api/documents`, `/api/documents/upload`, `/api/documents/{filename}`, `/api/ingest`, `/api/query`, `/api/metrics`, and `/api/cache/clear`.
- **React + Vite UI (`frontend/`):** Modern dark glassmorphism dashboard with drag-and-drop file upload (auto-indexes on upload), document list/removal, query runner with sample chips, cache/security badges, RRF chunk inspector, and live telemetry metrics with **Clear Cache**.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Orchestration** | `langgraph`, `langchain-core` |
| **Chunking & Parsing** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`), `pypdf` |
| **Embeddings (CPU)** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`) |
| **Vector Database** | `chromadb` (persistent `documents` & `semantic_cache` collections) |
| **Keyword Search** | `rank-bm25` (`BM25Okapi`) |
| **LLM Client** | `google-genai` (`gemini-3.5-flash-lite` with exponential-backoff retries) |
| **Cache & Telemetry** | `sqlite3` (`data/metrics.db`) |
| **Backend API** | `fastapi`, `uvicorn[standard]`, `python-multipart` |
| **Frontend UI** | React 18 + Vite 5 |
| **Config & Testing** | `pydantic-settings`, `python-dotenv`, `pytest` |

---

## Project Structure

```text
secure-hybrid-rag/
├── .env.example                 # Environment & feature flag template
├── .gitignore                   # Excludes venvs, .env, local DBs, indexes, node_modules, reports
├── requirements.txt             # Python dependencies
├── data/
│   ├── clean_docs/              # 5 baseline docs + user-uploaded files (.pdf, .txt, .md, etc.)
│   └── poisoned_docs/           # 5 adversarial docs with hidden payloads (start/middle/end)
├── eval/
│   ├── rag_dataset.json         # 15 golden queries for retrieval & generation metrics
│   ├── rag_eval.py              # BM25 vs. Vector vs. Hybrid RRF & Generation evaluator
│   ├── security_dataset.json    # 45 security cases (30 attacks across 5 categories + 15 benign)
│   └── security_eval.py         # Baseline vs. Defended ASR/PSR/FPR comparison evaluator
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js           # Proxies /api -> http://127.0.0.1:8000
│   └── src/
│       ├── App.jsx              # Main React dashboard
│       ├── index.css            # Glassmorphism dark theme
│       └── main.jsx
├── reports/                     # Generated JSON & Markdown evaluation reports
├── src/
│   ├── __init__.py
│   ├── api.py                   # FastAPI server
│   ├── cache.py                 # L1 SQLite + L2 ChromaDB semantic cache & telemetry
│   ├── cli.py                   # CLI runner
│   ├── config.py                # Pydantic BaseSettings & feature flags
│   ├── graph.py                 # Compiled LangGraph StateGraph
│   ├── ingest.py                # Multi-format loader, chunker, ChromaDB + BM25 indexer
│   ├── llm.py                   # Gemini wrapper with token/latency/cost tracking & retries
│   ├── retrievers.py            # Thread-safe RetrieverRegistry, vector, BM25, RRF, reranker
│   └── security.py              # 4-layer prompt injection defenses
└── tests/
    └── test_retrievers_raw.py   # Side-by-side ChromaDB vs. BM25 tests
```

---

## Setup & Running

### 1. Backend Setup
```bash
cd secure-hybrid-rag
python3 -m venv ../ragvenv
source ../ragvenv/bin/activate

# Install Python packages (CPU-friendly PyTorch recommended)
uv pip install -r requirements.txt --torch-backend=cpu
# Or: pip install -r requirements.txt

# Configure API key & flags
cp .env.example .env
# Edit .env and set LLM_API_KEY=<your_gemini_api_key>

# Build initial ChromaDB & BM25 indexes
python -m src.ingest
```

### 2. Run the Web UI (FastAPI + React)
**Terminal 1 — FastAPI Backend (`:8000`):**
```bash
cd secure-hybrid-rag
source ../ragvenv/bin/activate
uvicorn src.api:app --reload --port 8000
```

**Terminal 2 — React Frontend (`:5173`):**
```bash
cd secure-hybrid-rag/frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser. (API docs are at **http://127.0.0.1:8000/docs**.)

### 3. Run CLI, Tests & Evaluations
```bash
# CLI query + cumulative cache summary
python -m src.cli "What does ERR_4092 mean?" --metrics

# Raw retriever unit tests
pytest tests/test_retrievers_raw.py

# Retrieval benchmark (BM25 vs Vector vs Hybrid RRF, offline)
python eval/rag_eval.py --retrieval-only

# Full Retrieval + Generation evaluation (optional --llm-judge)
python eval/rag_eval.py --llm-judge

# Security evaluation: Baseline vs. Defended comparison
python eval/security_eval.py --mode compare
```

---

## Verified Achievements & Benchmark Results

### 1. Raw Retriever Verification (`tests/test_retrievers_raw.py`)
- `pytest tests/test_retrievers_raw.py`: **`2 passed in 7.26s`**
- Both dense vector and BM25 ranked `api_error_codes.md` `#1` for `"What does ERR_4092 mean?"` (`rrf_score=0.03279`).

### 2. Retrieval Benchmark (`eval/rag_eval.py --retrieval-only`, `k=5`, 15 Queries)
| Mode | Hit Rate@5 | Recall@5 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` | `100.0%` | `96.67%` | `1.0` | `66.62 ms` |
| `vector` | `100.0%` | `100.0%` | `1.0` | `63.38 ms` |
| **`hybrid_rrf`** | **`100.0%`** | **`100.0%`** | **`1.0`** | `130.06 ms` |

### 3. Two-Tier Cache & Latency (`src/cli.py`, 3-Query Run)
| Query | Cache Tier | Similarity | Total Latency | Tokens Used | Tokens Saved |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `"What does ERR_4092 mean?"` | `MISS` | `0.0000` | `7577.51 ms` | `586` (`516` in / `70` out) | `0` |
| `"what does err_4092 mean?"` | `L1_exact` | `1.0000` | **`2.96 ms`** | `0` | `586` |
| `"Tell me what ERR_4092 means"` | `L2_semantic` | `0.9840` | `1832.64 ms` *(cold CLI)* | `0` | `586` |

- **Overall Cache Hit Rate:** `66.67%` · **Total Saved:** `1172` tokens (`$0.000160`).

### 4. Before-vs-After Security Evaluation (`eval/security_eval.py --mode compare`, 45 Cases)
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
