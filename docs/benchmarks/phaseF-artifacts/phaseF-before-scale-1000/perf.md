# Performance benchmark: scale-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic scale tier (999 records / 100 queries)
- Recorded: 2026-12-27T05:38:18.824038+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4512.65 ms
- First recall latency: 210.55 ms

## Ingestion

- Records: 999, failed: 0
- Ops/sec: 49.52
- P50/P95 ms: 10086.50 / 10197.62
- RSS peak MB: 675.55

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 83.0% | 83.0% | 0.720 | 0.749 | 54.11 | 64.94 | 69.91 | 18.8 | 18.2 | 1.00 | 4.0 | 0.00 |
| 1 | 100 | 83.0% | 83.0% | 0.720 | 0.749 | 53.31 | 67.89 | 74.87 | 18.9 | 18.2 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 46 | 100.0% | 0.913 | 0.936 |
| preference | 54 | 68.5% | 0.556 | 0.590 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 83.0% | 83.0% | 0.720 | 0.749 | 23.80 | 30.61 | 33.45 | 39.9 | 18.2 | 1.00 | 4.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 46 | 100.0% | 0.913 | 0.936 |
| preference | 54 | 68.5% | 0.556 | 0.590 |
