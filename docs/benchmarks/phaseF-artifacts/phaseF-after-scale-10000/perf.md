# Performance benchmark: scale-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic scale tier (10000 records / 100 queries)
- Recorded: 2026-12-27T05:37:35.907385+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4704.32 ms
- First recall latency: 690.16 ms

## Ingestion

- Records: 10000, failed: 0
- Ops/sec: 161.82
- P50/P95 ms: 3074.96 / 4105.85
- RSS peak MB: 849.09

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 60.90 | 69.16 | 73.42 | 18.5 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 60.66 | 66.91 | 68.21 | 18.6 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 54 | 100.0% | 1.000 | 1.000 |
| preference | 46 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 61.18 | 68.48 | 69.05 | 18.4 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 54 | 100.0% | 1.000 | 1.000 |
| preference | 46 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 0/0/0
- Load ms/predict ms/timeouts: 82.9535000375472/0.0/0
- Backend/INT8/ready: torch/False/True
