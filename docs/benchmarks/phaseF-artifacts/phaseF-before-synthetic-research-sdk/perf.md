# Performance benchmark: synthetic-research-sdk

- Path: `sdk_public_recall`
- Dataset: original synthetic workload (288 records / 96 questions)
- Recorded: 2026-12-27T05:13:46.920305+00:00
- Platform: macOS-15.8.4-arm64-arm-64bit-Mach-O (10 CPUs)
- Embedding: `/Users/rexdivakar/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Reranker: `/Users/rexdivakar/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a`

## Cold start

- Client/service init/ingest overhead timing: 4453.54 ms
- First recall latency: 128.24 ms

## Ingestion

- Records: 288, failed: 0
- Ops/sec: 52.36
- P50/P95 ms: 5499.75 / 5499.75
- RSS peak MB: 669.59

## warm_unique

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 0.884 | 0.914 | 29.86 | 40.75 | 46.02 | 32.9 | 17.1 | 1.00 | 2.0 | 0.00 |
| 1 | 96 | 100.0% | 100.0% | 0.884 | 0.914 | 29.44 | 36.57 | 46.61 | 33.9 | 17.1 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 0.785 | 0.841 |

## repeated_queries

| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96 | 100.0% | 100.0% | 0.884 | 0.914 | 14.55 | 19.86 | 22.16 | 64.7 | 17.1 | 1.00 | 2.0 | 0.00 |

### Per category

| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fact | 44 | 100.0% | 1.000 | 1.000 |
| preference | 52 | 100.0% | 0.785 | 0.841 |
