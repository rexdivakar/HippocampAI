# Performance benchmark: holdout-sdk

- Path: `sdk_public_recall`
- Dataset: Phase 30 held-out synthetic (disjoint names/seed)
- Recorded: 2026-12-27T05:44:41.239746+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4904.55 ms
- First recall latency: 28.79 ms

## Ingestion

- Records: 160, failed: 0
- Ops/sec: 207.79
- P50/P95 ms: 769.87 / 769.87
- RSS peak MB: 685.67

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 14.05 | 30.58 | 36.67 | 53.4 | 5.0 | 1.00 | 1.0 | 0.00 |
| 1 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 13.84 | 26.91 | 36.05 | 58.0 | 5.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 40 | 100.0% | 1.000 | 1.000 |
| identifier | 40 | 100.0% | 1.000 | 1.000 |
| preference | 40 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 13.14 | 25.80 | 30.31 | 69.2 | 5.0 | 1.00 | 1.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 40 | 100.0% | 1.000 | 1.000 |
| identifier | 40 | 100.0% | 1.000 | 1.000 |
| preference | 40 | 100.0% | 1.000 | 1.000 |

## Reranker runtime

- Calls/pairs/predict_pairs: 120/1800/1200
- Load ms/predict ms/timeouts: 128.12633300200105/949.1183299105614/0
- Backend/INT8/ready: torch/False/True
