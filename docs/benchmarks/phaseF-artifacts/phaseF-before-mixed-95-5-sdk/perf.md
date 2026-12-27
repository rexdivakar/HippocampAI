# Performance benchmark: mixed-95-5-sdk

- Path: `sdk_public_recall`
- Dataset: synthetic mixed workload (95% fact / 5% preference queries)
- Recorded: 2026-12-27T05:14:08.759789+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4422.67 ms
- First recall latency: 121.98 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 50.26
- P50/P95 ms: 5729.79 / 5729.79
- RSS peak MB: 664.47

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.990 | 0.993 | 29.85 | 40.51 | 49.71 | 34.1 | 16.0 | 1.00 | 2.0 | 0.00 |
| 1 | 100 | 100.0% | 100.0% | 0.990 | 0.993 | 30.03 | 36.04 | 41.87 | 34.4 | 16.0 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 95 | 100.0% | 1.000 | 1.000 |
| preference | 5 | 100.0% | 0.800 | 0.852 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 100.0% | 100.0% | 0.990 | 0.993 | 14.58 | 20.73 | 22.98 | 64.4 | 16.0 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 95 | 100.0% | 1.000 | 1.000 |
| preference | 5 | 100.0% | 0.800 | 0.852 |
