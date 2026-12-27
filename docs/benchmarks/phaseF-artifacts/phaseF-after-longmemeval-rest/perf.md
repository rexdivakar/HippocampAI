# Performance benchmark: longmemeval-rest

- Path: `rest_public_api`
- Dataset: LongMemEval-S fixed 6-question retrieval subset
- Recorded: 2026-12-27T05:44:24.789908+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 32557.59 ms
- First recall latency: 902.00 ms

## Ingestion

- Records: 4125, failed: 0
- Ops/sec: 126.78
- P50/P95 ms: 3966.68 / 4534.11
- RSS peak MB: 2405.31

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 100.0% | 100.0% | 0.764 | 0.813 | 71.06 | 76.80 | 77.62 | 14.7 | 12.5 | 1.00 | 1.0 | 0.00 |
| 1 | 6 | 100.0% | 100.0% | 0.764 | 0.813 | 71.41 | 74.92 | 75.28 | 15.0 | 12.5 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 100.0% | 1.000 | 0.877 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 100.0% | 0.333 | 0.571 |

## cache_hit_repeat

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 100.0% | 100.0% | 0.764 | 0.813 | 2.16 | 2.74 | 2.87 | 440.6 | 0.0 | 0.00 | 0.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 100.0% | 1.000 | 0.877 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 100.0% | 0.333 | 0.571 |

## REST batch ingestion

- Status: 201, created 4125/4125
- Ops/sec: 126.78
