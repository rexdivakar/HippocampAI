# Performance benchmark: scale-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic scale tier (9999 records / 100 queries)
- Recorded: 2026-12-27T05:42:11.061213+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4362.39 ms
- First recall latency: 393.81 ms

## Ingestion

- Records: 9999, failed: 0
- Ops/sec: 50.43
- P50/P95 ms: 10307.32 / 10751.81
- RSS peak MB: 683.38

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.823 | 0.868 | 57.93 | 72.09 | 83.12 | 16.6 | 18.9 | 1.00 | 4.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 0.823 | 0.868 | 56.76 | 67.72 | 71.55 | 17.5 | 18.9 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 56 | 100.0% | 0.955 | 0.967 |
| preference | 44 | 100.0% | 0.656 | 0.742 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.823 | 0.868 | 39.98 | 48.69 | 51.21 | 24.4 | 18.9 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 56 | 100.0% | 0.955 | 0.967 |
| preference | 44 | 100.0% | 0.656 | 0.742 |
