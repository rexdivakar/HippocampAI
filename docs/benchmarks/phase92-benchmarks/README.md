# Phase 92 benchmark artifacts

Clean-commit retrieval-only adapted-protocol artifacts measured on commit
`08cf29576955bcaeda42c1be8e1deeffcbe1c60a` (`dirty=False`) with fresh local Qdrant `v1.20.4` and SQLite state
per native run, `LLM_PROVIDER=none`, `ENABLE_SPAN_VECTORS=false`,
`ENABLE_TELEMETRY=false`, `EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`.

## Engine reports (Track B native HippocampAI, adapted retrieval-only)

- `longmemeval_full_engine_metrics.json` / `.md` / `.summary.csv` / `.raw.json.gz`
- `locomo_full_engine_*`
- `beir_scifact_hippocampai_*`
- `additional_beir/beir_nfcorpus_hippocampai_*` (new BEIR NFCorpus dataset)
- `memoryagentbench/mab_conflict_resolution_hippocampai_*` (retrieval-only diagnostic; QA blocked)
- `repeats/longmemeval_full_engine_r2_*`, `repeats/locomo_full_engine_r2_*` (clean-state repeat runs)

## Track A controlled sparse BM25 baselines (same commit; kept separate)

- `baselines/longmemeval_bm25_session_*`
- `baselines/locomo_bm25_turn_*`
- `baselines/beir_scifact_bm25_*`
- `additional_beir/beir_nfcorpus_bm25_*`
- `memoryagentbench/mab_conflict_resolution_bm25_*` (retrieval-only diagnostic)

## Provenance, uncertainty and reproducibility

- `commands.json` — exact argv, environment, dependency versions and dataset pins.
- `p99_latency.json` — P50/P95/P99 recomputed from packaged raw latencies and verified.
- `variability.json` — two independent clean-state full runs for LongMemEval-S and LoCoMo.
- `blocked/*.json` — availability/blocked status artifacts (no fabricated scores).
- `../phase91/loadtest_local_api_qdrant.json` — Phase 91 isolated HTTP API + Qdrant load substitute.

Generated detailed, gate, variability and blocked tables are maintained from
`bench/benchmark_manifest.json` in [`docs/benchmarks.md`](../../benchmarks.md);
narrative and honest gaps are in
[`docs/PHASE92_BENCHMARK_EVALUATION.md`](../../PHASE92_BENCHMARK_EVALUATION.md).

CI runs `python -m bench.generate_readme_charts --check` to fail stale charts or
marked tables relative to this manifest and its measured artifacts.
