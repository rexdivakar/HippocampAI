# Performance benchmark: synthetic-research-rest

- Path: `rest_public_api`
- Dataset: original synthetic workload (288 records / 96 questions)
- Recorded: 2026-12-27T05:19:55.325689+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 984.09 ms
- First recall latency: 193.46 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 292.87
- P50/P95 ms: 983.38 / 983.38
- RSS peak MB: 748.64

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 34.25 | 39.10 | 42.31 | 29.0 | 19.4 | 1.00 | 3.0 | 0.00 |
| 1 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 34.50 | 41.91 | 47.41 | 28.8 | 19.4 | 1.00 | 3.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 1.000 | 1.000 |

## cache_hit_repeat

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 2.11 | 2.36 | 2.57 | 466.5 | 0.0 | 0.00 | 0.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 1.000 | 1.000 |

## REST batch ingestion

- Status: 201, created 288/288
- Ops/sec: 292.87
