# Performance benchmark: mixed-80-20-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic mixed workload (80% fact / 20% preference queries)
- Recorded: 2026-12-27T05:23:13.946064+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4655.85 ms
- First recall latency: 34.24 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 254.22
- P50/P95 ms: 1132.77 / 1132.77
- RSS peak MB: 682.59

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 17.18 | 30.12 | 49.79 | 51.3 | 0.0 | 1.00 | 1.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 17.17 | 21.49 | 28.90 | 56.5 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 80 | 100.0% | 1.000 | 1.000 |
| preference | 20 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 1.000 | 1.000 | 17.02 | 31.69 | 43.20 | 54.1 | 0.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 80 | 100.0% | 1.000 | 1.000 |
| preference | 20 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 0/0/0
- Load ms/predict ms/timeouts: 76.98658300796524/0.0/0
- Backend/INT8/ready: torch/False/True
