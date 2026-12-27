# Performance benchmark: smoke-sdk

- Path: `sdk_public_recall`
- Dataset: original synthetic workload (72 records / 48 questions)
- Recorded: 2026-12-27T05:13:05.623652+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4430.68 ms
- First recall latency: 143.96 ms

## Ingestion

- Records: 72, failed: 0
- Ops/sec: 35.74
- P50/P95 ms: 2014.45 / 2014.45
- RSS peak MB: 674.09

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 0.958 | 0.969 | 46.33 | 55.36 | 56.96 | 22.2 | 18.1 | 1.00 | 2.0 | 0.00 |
| 1 | 48 | 100.0% | 100.0% | 0.958 | 0.969 | 45.59 | 61.34 | 137.86 | 20.9 | 18.1 | 1.00 | 2.0 | 0.00 |
| 2 | 48 | 100.0% | 100.0% | 0.958 | 0.969 | 45.51 | 53.70 | 54.94 | 22.8 | 18.1 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 0.917 | 0.938 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48 | 100.0% | 100.0% | 0.958 | 0.969 | 13.71 | 18.95 | 19.75 | 68.3 | 18.1 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 24 | 100.0% | 1.000 | 1.000 |
| preference | 24 | 100.0% | 0.917 | 0.938 |
