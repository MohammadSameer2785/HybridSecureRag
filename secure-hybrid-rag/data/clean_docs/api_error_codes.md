# API Error Codes & Troubleshooting Guide

**Document ID:** `DOC-API-ERR-v3`  
**Service:** Core Inference & Retrieval Gateway (`/v2/query`)  

## Error Handling Philosophy

Our gateway uses structured JSON error payloads to distinguish transient infrastructure pressure from deterministic client-side validation failures. Clients should only apply exponential backoff with jitter to retryable `5xx` or explicit rate-limit responses, while `4xx` configuration errors require correcting the request payload or credentials before retrying.

## Common Error Codes

| Error Code | HTTP Status | Retryable | Description & Remediation |
| :--- | :---: | :---: | :--- |
| `ERR_4018` | `401` | No | **Expired or Malformed Bearer Token.** Verify the `Authorization: Bearer <token>` header and rotate keys if older than **90 days**. |
| `ERR_4092` | `409` | Conditional | **Vector Index Lock Conflict.** Occurs when a document ingestion batch (`POST /v2/index`) collides with an active compaction job on the same namespace. Wait **1,500 ms** and retry up to **3 times**. |
| `ERR_4290` | `429` | Yes | **Tenant Rate Limit Exceeded.** Default quota is **120 requests/minute** (`X-RateLimit-Remaining: 0`). Honor the `Retry-After` header before resuming. |
| `ERR_5031` | `503` | Yes | **Semantic Cache Backend Timeout.** SQLite/vector cache lookup exceeded the **800 ms** circuit-breaker budget. The gateway automatically falls back to direct retrieval if `X-Cache-Bypass: true` is set. |
| `ERR_5044` | `504` | Yes | **Upstream LLM Generation Timeout.** Model inference did not complete within **30 seconds**. Reduce `max_tokens` below **2048** or switch to a lower-latency model tier. |

## Recommended Retry Strategy

For retryable errors (`ERR_4092`, `ERR_4290`, `ERR_5031`, `ERR_5044`), use truncated exponential backoff starting at **500 ms**, multiplying by **2x** per attempt, with **±20% random jitter** and a maximum of **4 retries**. Log the `X-Request-Id` header (`req_...`) when opening a support ticket.
