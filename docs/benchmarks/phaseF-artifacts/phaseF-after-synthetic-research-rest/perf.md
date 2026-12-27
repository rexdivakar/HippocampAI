# Performance benchmark: synthetic-research-rest

- Path: `rest_public_api`
- Dataset: original synthetic workload (288 records / 96 questions)
- Recorded: 2026-12-27T05:22:26.679028+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 863.19 ms
- First recall latency: 35.38 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 333.93
- P50/P95 ms: 862.44 / 862.44
- RSS peak MB: 756.02

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 18.66 | 23.05 | 25.60 | 52.2 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 18.73 | 21.76 | 22.39 | 52.3 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 1.000 | 1.000 |

## cache_hit_repeat

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 1.000 | 1.000 | 1.95 | 2.22 | 2.31 | 503.5 | 0.0 | 0.00 | 0.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 1.000 | 1.000 |

## REST batch ingestion

- Status: 201, created 288/288
- Ops/sec: 333.93
