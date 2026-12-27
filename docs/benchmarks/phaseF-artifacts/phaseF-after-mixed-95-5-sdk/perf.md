# Performance benchmark: mixed-95-5-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic mixed workload (95% fact / 5% preference queries)
- Recorded: 2026-12-27T05:22:58.361826+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4616.15 ms
- First recall latency: 36.67 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 252.38
- P50/P95 ms: 1141.02 / 1141.02
- RSS peak MB: 679.92

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 17.27 | 29.37 | 34.47 | 50.3 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 16.98 | 20.02 | 29.52 | 56.5 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 95 | 100.0% | 1.000 | 1.000 |
| preference | 5 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 17.23 | 31.10 | 37.92 | 52.3 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 95 | 100.0% | 1.000 | 1.000 |
| preference | 5 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 0/0/0
- Load ms/predict ms/timeouts: 73.48554203053936/0.0/0
- Backend/INT8/ready: torch/False/True
