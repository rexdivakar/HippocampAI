# Performance benchmark: smoke-sdk

- Path: `sdk_public_recall`
- Dataset: original synthetic workload (72 records / 48 questions)
- Recorded: 2026-12-27T05:21:47.195278+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4729.14 ms
- First recall latency: 35.27 ms

## Ingestion

- Records: 72, failed: 0
- Ops/sec: 142.45
- P50/P95 ms: 505.38 / 505.38
- RSS peak MB: 678.38

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 11.22 | 16.68 | 19.92 | 83.1 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 11.22 | 15.31 | 16.18 | 85.6 | 0.0 | 1.00 | 1.0 | 0.00 |
| 2 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 11.64 | 23.02 | 27.82 | 76.9 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 11.11 | 14.54 | 15.05 | 85.8 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 0/0/0
- Load ms/predict ms/timeouts: 74.65862500248477/0.0/0
- Backend/INT8/ready: torch/False/True
