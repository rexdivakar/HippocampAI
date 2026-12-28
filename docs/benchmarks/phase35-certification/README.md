# Phase 35 retrieval/payload optimization branch artifacts

Working-branch actual-dataset reruns for Phase 35 (balanced profile with the new
defaults: `TOP_K_QDRANT=80`, balanced rerank cap 20,
`RERANK_MAX_PAIR_TOKENS=64`, `RERANK_MAX_QUERY_CHARS=160`,
`ENABLE_TELEMETRY=false`, `LLM_PROVIDER=none`, retrieval-only `--no-qa`, label
`preliminary`, track `B_native_memory_engine`, Qdrant v1.20.4, local MPS/CPU).
These are working-tree preliminary evidence; a clean-commit recertification
rerun remains tracked under Phase J. They do not replace the committed Phase 26
certification baseline.

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json`

Metrics/provenance summary files include overall/by-category metrics, bootstrap
confidence intervals, ingestion throughput, per-question retrieval profile /
rerank diagnostics, environment/config provenance, and failure records.
Narrative, Pareto tradeoffs and honest target status:
[`../../PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md`](../../archive/phases/PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md).
