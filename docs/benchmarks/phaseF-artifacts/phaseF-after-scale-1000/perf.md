# Performance benchmark: scale-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic scale tier (1000 records / 100 queries)
- Recorded: 2026-12-27T05:36:07.978277+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4814.78 ms
- First recall latency: 95.43 ms

## Ingestion

- Records: 1000, failed: 0
- Ops/sec: 214.54
- P50/P95 ms: 2330.41 / 2573.85
- RSS peak MB: 716.55

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 22.95 | 35.68 | 47.14 | 39.7 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 22.54 | 27.11 | 28.42 | 43.5 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 46 | 100.0% | 1.000 | 1.000 |
| preference | 54 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 22.78 | 28.85 | 29.31 | 43.1 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 46 | 100.0% | 1.000 | 1.000 |
| preference | 54 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 0/0/0
- Load ms/predict ms/timeouts: 126.99712498579174/0.0/0
- Backend/INT8/ready: torch/False/True
