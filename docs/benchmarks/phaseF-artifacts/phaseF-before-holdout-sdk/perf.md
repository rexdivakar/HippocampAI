# Performance benchmark: holdout-sdk

- Path: `sdk_public_recall`
- Dataset: Phase 30 held-out synthetic (disjoint names/seed)
- Recorded: 2026-12-27T05:15:07.435230+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4425.73 ms
- First recall latency: 145.18 ms

## Ingestion

- Records: 160, failed: 0
- Ops/sec: 46.43
- P50/P95 ms: 3446.07 / 3446.07
- RSS peak MB: 659.86

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 21.55 | 34.92 | 40.56 | 42.5 | 10.5 | 1.00 | 2.0 | 0.00 |
| 1 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 21.52 | 30.87 | 43.01 | 43.3 | 10.5 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 40 | 100.0% | 1.000 | 1.000 |
| identifier | 40 | 100.0% | 1.000 | 1.000 |
| preference | 40 | 100.0% | 1.000 | 1.000 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 100.0% | 100.0% | 1.000 | 1.000 | 12.55 | 16.75 | 18.03 | 77.3 | 10.5 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 40 | 100.0% | 1.000 | 1.000 |
| identifier | 40 | 100.0% | 1.000 | 1.000 |
| preference | 40 | 100.0% | 1.000 | 1.000 |
