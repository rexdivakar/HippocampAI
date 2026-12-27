# Performance benchmark: longmemeval-sdk

- Path: `sdk_public_recall`
- Dataset: LongMemEval-S fixed 6-question retrieval subset
- Recorded: 2026-12-27T05:43:39.336378+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 5023.62 ms
- First recall latency: 986.63 ms

## Ingestion

- Records: 4125, failed: 0
- Ops/sec: 111.50
- P50/P95 ms: 4537.91 / 4971.87
- RSS peak MB: 2323.41

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 100.0% | 100.0% | 0.792 | 0.834 | 61.66 | 64.94 | 65.06 | 17.6 | 12.5 | 1.00 | 1.0 | 0.00 |
| 1 | 6 | 100.0% | 100.0% | 0.792 | 0.834 | 56.72 | 62.24 | 62.53 | 18.5 | 12.5 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 100.0% | 1.000 | 0.920 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 100.0% | 0.500 | 0.651 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 100.0% | 100.0% | 0.792 | 0.834 | 33.11 | 35.16 | 35.29 | 30.7 | 12.5 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| knowledge-update | 1 | 100.0% | 1.000 | 1.000 |
| multi-session | 1 | 100.0% | 1.000 | 0.920 |
| single-session-assistant | 1 | 100.0% | 1.000 | 1.000 |
| single-session-preference | 1 | 100.0% | 0.250 | 0.431 |
| single-session-user | 1 | 100.0% | 1.000 | 1.000 |
| temporal-reasoning | 1 | 100.0% | 0.500 | 0.651 |

## Reranker runtime

- Calls/pairs/predict_pairs: 15/225/150
- Load ms/predict ms/timeouts: 123.09545802418143/268.18845799425617/0
- Backend/INT8/ready: torch/False/True
