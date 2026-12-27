# Performance benchmark: longmemeval-sdk

- Path: `sdk_public_recall`
- Dataset: LongMemEval-S fixed 6-question retrieval subset
- Recorded: 2026-12-27T05:18:27.006271+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4277.46 ms
- First recall latency: 765.14 ms

## Ingestion

- Records: 4125, failed: 0
- Ops/sec: 30.98
- P50/P95 ms: 31.82 / 49.73
- RSS peak MB: 2406.50

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 83.3% | 100.0% | 0.750 | 0.718 | 107.44 | 133.25 | 138.24 | 9.2 | 18.3 | 1.00 | 4.0 | 0.00 |
| 1 | 6 | 83.3% | 100.0% | 0.750 | 0.718 | 105.71 | 111.36 | 111.50 | 9.7 | 18.3 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 50.0% | 1.000 | 0.613 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 50.0% | 0.250 | 0.264 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 83.3% | 100.0% | 0.750 | 0.718 | 43.35 | 46.12 | 46.70 | 23.9 | 18.3 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 50.0% | 1.000 | 0.613 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 50.0% | 0.250 | 0.264 |
