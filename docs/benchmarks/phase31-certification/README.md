# Phase 31 retrieval/ingestion branch artifacts

Working-branch actual-dataset reruns for Phase 31 (balanced profile, default
engine config, `LLM_PROVIDER=none`, retrieval-only `--no-qa`, label
`preliminary`, track `B_native_memory_engine`, Qdrant v1.20.4, local CPU).
These are not yet clean-commit `adapted`-label recertification artifacts; they
replace nothing under `docs/benchmarks/phase26-certification/`, which remains
the latest committed certification baseline.

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json`

Metrics/provenance summary files include overall/by-category metrics, bootstrap
confidence intervals, ingestion throughput, environment/config provenance, and
failure records. Narrative and honest target status:
[`../../PHASE31_RETRIEVAL_QUALITY_AND_INGESTION.md`](../../archive/phases/PHASE31_RETRIEVAL_QUALITY_AND_INGESTION.md).
