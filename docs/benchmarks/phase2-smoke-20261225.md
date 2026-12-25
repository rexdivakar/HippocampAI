# Isolated baseline smoke report

- **Timestamp:** 2026-12-25T19:51:04.278385+00:00
- **Commit:** `db415d3090ed92b86456a014241ac8cf3a00d436`
- **Profile:** smoke (seed 24012, K=5)
- **Embedding:** BAAI/bge-small-en-v1.5
- **Python/platform:** 3.13.17 / macOS-15.8.4-arm64-arm-64bit-Mach-O
- **Qdrant:** non-loopback (version 1.20.2)
- **Redis:** non-loopback DB 15

## Overall

| Metric | Value |
| --- | --- |
| Records | 72 |
| Queries | 48 |
| Evidence Recall@5 | 0.9583 |
| Hit@5 | 0.9583 |
| MRR@5 | 0.7774 |
| Retrieval P50 (ms) | 63.37 |
| Retrieval P95 (ms) | 77.19 |
| Ingestion (ops/sec) | 11.62 |
| Unmapped/returned hits | 0 / 240 |
| Isolation passed | True |

## By category

| Category | Queries | Recall@5 | Hit@5 | MRR@5 |
| --- | --- | --- | --- | --- |
| fact | 24 | 1.0000 | 1.0000 | 1.0000 |
| preference | 24 | 0.9167 | 0.9167 | 0.5549 |

## Storage audit

```json
[
  {
    "expected_unique_texts": 72,
    "group": "synthetic",
    "missing_unique_texts": 0,
    "stored_unique_texts": 72,
    "submitted_records": 72,
    "unexpected_unique_texts": 0
  }
]
```

This is a synthetic smoke workload, not a production-capacity claim.
