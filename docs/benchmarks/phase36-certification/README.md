# Phase 36 ingestion-throughput branch artifacts

Working-branch actual-dataset reruns for Phase 36 (same balanced defaults as
Phase 35, `ENABLE_TELEMETRY=false`, `LLM_PROVIDER=none`, retrieval-only
`--no-qa`, label `preliminary`, track `B_native_memory_engine`, Qdrant v1.20.4,
local MPS/CPU). These are working-tree preliminary evidence; clean-commit
recertification remains Phase J.

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json`

Phase 36 changes are ingestion-path only (batched durable mutation transactions,
snapshot reuse, empty-tenant dedup early exit, prompt-injection prefilter,
telemetry-gated creation events). LongMemEval ingestion improved 72.0 -> 88.1
rec/s (target >=100 still unmet) and LoCoMo ingestion 156.8 -> 191.1 rec/s.
LoCoMo retrieval P95 in this run showed MPS/environment variance (81.1 ms vs
Phase 35 48.9 ms on unchanged retrieval code); both measurements are retained
honestly and clean-commit recertification is needed. Narrative:
[`../../PHASE36_INGESTION_THROUGHPUT_OPTIMIZATION.md`](../../archive/phases/PHASE36_INGESTION_THROUGHPUT_OPTIMIZATION.md).
