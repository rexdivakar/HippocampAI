# Performance benchmark: mixed-80-20-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic mixed workload (80% fact / 20% preference queries)
- Recorded: 2026-12-27T05:14:30.556463+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4378.06 ms
- First recall latency: 136.02 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 51.97
- P50/P95 ms: 5541.26 / 5541.26
- RSS peak MB: 663.55

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.947 | 0.960 | 30.92 | 40.48 | 43.33 | 33.2 | 16.7 | 1.00 | 2.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 0.947 | 0.960 | 30.13 | 39.96 | 44.50 | 33.3 | 16.7 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 80 | 100.0% | 1.000 | 1.000 |
| preference | 20 | 100.0% | 0.733 | 0.802 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.947 | 0.960 | 14.60 | 19.75 | 21.32 | 64.8 | 16.7 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 80 | 100.0% | 1.000 | 1.000 |
| preference | 20 | 100.0% | 0.733 | 0.802 |
