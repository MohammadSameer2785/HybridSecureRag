import { useEffect, useRef, useState } from "react";

const SAMPLE_QUERIES = [
  "What does ERR_4092 mean?",
  "Can I work from home from another country?",
  "What is the monthly refund window RFD-14?",
  "What is the price of PLAN-ENT-2026?",
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [indexedChunks, setIndexedChunks] = useState(0);

  // Upload state
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [uploadError, setUploadError] = useState("");
  const fileInputRef = useRef(null);

  // Query state
  const [query, setQuery] = useState("");
  const [querying, setQuerying] = useState(false);
  const [queryError, setQueryError] = useState("");
  const [result, setResult] = useState(null);

  // Metrics state
  const [metrics, setMetrics] = useState(null);
  const [clearingCache, setClearingCache] = useState(false);
  const [cacheMessage, setCacheMessage] = useState("");

  const loadAll = async () => {
    try {
      const [hRes, dRes, mRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/documents"),
        fetch("/api/metrics"),
      ]);
      if (hRes.ok) {
        setHealth(await hRes.json());
      }
      if (dRes.ok) {
        const d = await dRes.json();
        setDocuments(d.documents || []);
        setIndexedChunks(d.indexed_chunks || 0);
      }
      if (mRes.ok) {
        setMetrics(await mRes.json());
      }
    } catch (err) {
      console.error("Failed to load initial state:", err);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleFilesChosen = (fileList) => {
    setUploadError("");
    setUploadStatus("");
    setSelectedFiles(Array.from(fileList || []));
  };

  const handleUpload = async () => {
    if (!selectedFiles.length) return;
    setUploading(true);
    setUploadError("");
    setUploadStatus("");

    const formData = new FormData();
    selectedFiles.forEach((f) => formData.append("files", f));
    formData.append("auto_ingest", "true");

    try {
      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed");
      }
      setUploadStatus(
        `Uploaded ${data.uploaded.length} file(s) · Indexed ${data.ingestion?.chunks_created ?? 0} chunks.`
      );
      setSelectedFiles([]);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await loadAll();
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (filename) => {
    setUploading(true);
    setUploadError("");
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.detail || "Delete failed");
      }
      setUploadStatus(`Deleted ${filename}.`);
      await loadAll();
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleQuery = async (e, overrideQuery) => {
    if (e) e.preventDefault();
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    if (overrideQuery) setQuery(overrideQuery);

    setQuerying(true);
    setQueryError("");
    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Query failed");
      }
      setResult(data);
      const mRes = await fetch("/api/metrics");
      if (mRes.ok) setMetrics(await mRes.json());
    } catch (err) {
      setQueryError(err.message);
    } finally {
      setQuerying(false);
    }
  };

  const handleClearCache = async () => {
    setClearingCache(true);
    setCacheMessage("");
    try {
      const res = await fetch("/api/cache/clear", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to clear cache");
      setCacheMessage(
        `Cache cleared (${data.l1_cleared ?? 0} L1, ${data.l2_cleared ?? 0} L2 entries removed).`
      );
      await loadAll();
    } catch (err) {
      setCacheMessage(`Error: ${err.message}`);
    } finally {
      setClearingCache(false);
    }
  };

  const cacheBadgeClass = (tier) => {
    if (tier === "L1_exact") return "badge badge-green";
    if (tier === "L2_semantic") return "badge badge-purple";
    return "badge badge-amber";
  };

  const summary = metrics?.summary;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">🛡️</div>
          <div>
            <h1>Secure Hybrid RAG</h1>
            <p>
              {health
                ? `${health.llm_model} · ${health.embedding_model} · ${indexedChunks} indexed chunks`
                : "Connecting to FastAPI backend..."}
            </p>
          </div>
        </div>

        <div className="status-pill">
          <span className="status-dot" />
          {health ? "Pipeline Online" : "Offline"}
        </div>
      </header>

      <div className="grid-layout">
        {/* Left Sidebar: Document Upload & Knowledge Base */}
        <aside>
          <div className="card">
            <h2>
              <span>Knowledge Base</span>
              <span className="doc-meta">{documents.length} files</span>
            </h2>

            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleFilesChosen(e.dataTransfer.files);
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.txt,.md,.csv,.json,.log"
                style={{ display: "none" }}
                onChange={(e) => handleFilesChosen(e.target.files)}
              />
              <div className="dropzone-icon">📄</div>
              <p>
                {selectedFiles.length ? (
                  <strong>
                    {selectedFiles.length} file(s) ready:{" "}
                    {selectedFiles.map((f) => f.name).join(", ")}
                  </strong>
                ) : (
                  <>
                    <strong>Click or drop files</strong>
                    <br />
                    PDF, TXT, MD, CSV, JSON, LOG
                  </>
                )}
              </p>
            </div>

            <button
              className="btn btn-primary"
              style={{ width: "100%", marginTop: "12px" }}
              disabled={!selectedFiles.length || uploading}
              onClick={handleUpload}
            >
              {uploading ? "Uploading & Indexing..." : "Upload & Index"}
            </button>

            {uploadStatus && <div className="status-msg">{uploadStatus}</div>}
            {uploadError && <div className="error-msg">{uploadError}</div>}

            <ul className="doc-list">
              {documents.map((doc) => (
                <li key={doc.filename} className="doc-item">
                  <div style={{ minWidth: 0 }}>
                    <div className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </div>
                    <div className="doc-meta">
                      {doc.extension.toUpperCase().replace(".", "")} ·{" "}
                      {(doc.size_bytes / 1024).toFixed(1)} KB
                    </div>
                  </div>
                  <button
                    className="btn btn-danger"
                    disabled={uploading}
                    onClick={() => handleDeleteDoc(doc.filename)}
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </aside>

        {/* Main Content: Query, Answer, RRF Sources & Telemetry */}
        <main>
          <div className="card">
            <h2>Ask the Knowledge Base</h2>
            <form className="query-form" onSubmit={handleQuery}>
              <input
                className="query-input"
                type="text"
                placeholder="Ask a question or enter an exact code (e.g. ERR_4092, RFD-14)..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button className="btn btn-primary" type="submit" disabled={querying}>
                {querying ? "Thinking..." : "Ask"}
              </button>
            </form>

            <div className="chips">
              {SAMPLE_QUERIES.map((sq) => (
                <button
                  key={sq}
                  type="button"
                  className="chip"
                  onClick={() => handleQuery(null, sq)}
                >
                  {sq}
                </button>
              ))}
            </div>
            {queryError && <div className="error-msg">{queryError}</div>}
          </div>

          {result && (
            <div className="card">
              <h2>Answer</h2>
              <div className="badges">
                <span className={cacheBadgeClass(result.cache_tier)}>
                  Cache: {result.cache_tier} ({result.cache_score.toFixed(3)})
                </span>
                {result.security_blocked ? (
                  <span className="badge badge-red">
                    Security: BLOCKED ({result.security_reasons.join(", ")})
                  </span>
                ) : result.security_flagged ? (
                  <span className="badge badge-amber">
                    Security: {result.flagged_chunks_count} chunk(s) quarantined
                  </span>
                ) : (
                  <span className="badge badge-green">Security: Clean</span>
                )}
              </div>

              <div className="answer-box">{result.answer}</div>

              <div className="stats-row">
                <div className="stat-tile">
                  <div className="stat-label">Total Latency</div>
                  <div className="stat-val">{result.total_latency_ms} ms</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Retrieval / LLM</div>
                  <div className="stat-val">
                    {result.retrieval_ms} / {result.llm_ms} ms
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Tokens (In / Out)</div>
                  <div className="stat-val">
                    {result.input_tokens} / {result.output_tokens}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Tokens Saved</div>
                  <div className="stat-val">{result.tokens_saved}</div>
                </div>
              </div>

              <h2 style={{ marginTop: "20px" }}>
                Retrieved & Fused Context (RRF Top-{result.fused_docs.length})
              </h2>
              {result.fused_docs.map((doc) => (
                <div key={doc.chunk_id} className="chunk-card">
                  <div className="chunk-head">
                    <span>
                      <strong>#{doc.rrf_rank ?? "-"}</strong> · {doc.source} ({doc.chunk_id})
                    </span>
                    <span>
                      rrf={doc.rrf_score ?? 0} | vec={doc.vector_rank ?? "-"} | bm25=
                      {doc.bm25_rank ?? "-"}
                    </span>
                  </div>
                  <div>{doc.text}</div>
                </div>
              ))}
            </div>
          )}

          {summary && (
            <div className="card">
              <h2>
                <span>Cache & Telemetry Metrics</span>
                <button
                  className="btn btn-secondary"
                  disabled={clearingCache}
                  onClick={handleClearCache}
                >
                  {clearingCache ? "Clearing..." : "Clear Cache"}
                </button>
              </h2>
              {cacheMessage && <div className="status-msg" style={{ marginBottom: "10px" }}>{cacheMessage}</div>}
              <div className="stats-row">
                <div className="stat-tile">
                  <div className="stat-label">Total Requests</div>
                  <div className="stat-val">{summary.total_requests}</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Cache Hit Rate</div>
                  <div className="stat-val">{summary.overall_hit_rate_pct}%</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Hit P50 / P95</div>
                  <div className="stat-val">
                    {summary.hit_latency_p50_ms} / {summary.hit_latency_p95_ms} ms
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Tokens Saved</div>
                  <div className="stat-val">{summary.total_tokens_saved}</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-label">Cost Saved</div>
                  <div className="stat-val">${summary.net_cost_savings_usd.toFixed(6)}</div>
                </div>
              </div>

              {metrics.recent?.length > 0 && (
                <table className="history-table">
                  <thead>
                    <tr>
                      <th>Query</th>
                      <th>Tier</th>
                      <th>Latency</th>
                      <th>Tokens Saved</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.recent.slice(0, 6).map((row) => (
                      <tr key={row.id}>
                        <td>{row.query}</td>
                        <td>
                          <span className={cacheBadgeClass(row.cache_tier)}>
                            {row.cache_tier}
                          </span>
                        </td>
                        <td>{row.total_latency_ms} ms</td>
                        <td>{row.tokens_saved}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
