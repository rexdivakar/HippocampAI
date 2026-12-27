# Performance benchmark: smoke-rest

- Path: `rest_public_api`
- Dataset: original synthetic workload (72 records / 48 questions)
- Recorded: 2026-12-27T05:21:57.981035+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 399.87 ms
- First recall latency: 23.49 ms

## Ingestion

- Records: 72, failed: 0
- Ops/sec: 180.15
- P50/P95 ms: 399.66 / 399.66
- RSS peak MB: 733.03

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 12.96 | 16.25 | 18.18 | 74.0 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 13.52 | 16.94 | 17.81 | 70.1 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 1.000 | 1.000 |

## cache_hit_repeat

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 1.92 | 2.17 | 2.29 | 508.3 | 0.0 | 0.00 | 0.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 1.000 | 1.000 |

## REST batch ingestion

- Status: 201, created 72/72
- Ops/sec: 180.15
