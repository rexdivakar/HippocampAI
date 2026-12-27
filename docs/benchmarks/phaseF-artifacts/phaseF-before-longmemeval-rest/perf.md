# Performance benchmark: longmemeval-rest

- Path: `rest_public_api`
- Dataset: LongMemEval-S fixed 6-question retrieval subset
- Recorded: 2026-12-27T05:19:21.975484+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 28651.54 ms
- First recall latency: 665.28 ms

## Ingestion

- Records: 4125, failed: 0
- Ops/sec: 144.07
- P50/P95 ms: 3519.18 / 3793.45
- RSS peak MB: 2406.00

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 83.3% | 100.0% | 0.783 | 0.747 | 88.47 | 98.26 | 100.01 | 11.5 | 18.3 | 1.00 | 3.0 | 0.00 |
| 1 | 6 | 83.3% | 100.0% | 0.783 | 0.747 | 87.92 | 95.85 | 96.32 | 11.4 | 18.3 | 1.00 | 3.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 50.0% | 1.000 | 0.613 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.500 | 0.631 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 50.0% | 0.200 | 0.237 |

## cache_hit_repeat

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 83.3% | 100.0% | 0.783 | 0.747 | 5.94 | 8.18 | 8.32 | 151.7 | 0.0 | 0.00 | 0.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 50.0% | 1.000 | 0.613 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.500 | 0.631 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 50.0% | 0.200 | 0.237 |

## REST batch ingestion

- Status: 201, created 4125/4125
- Ops/sec: 144.07
