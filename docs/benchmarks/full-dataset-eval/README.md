# Full-dataset retrieval evaluation artifacts

Clean-commit retrieval-only adapted-protocol artifacts measured at commit
`08cf29576955bcaeda42c1be8e1deeffcbe1c60a` (`dirty=False`), HippocampAI
`0.6.1`, fresh disposable local Qdrant storage `v1.20.4` and SQLite state per
native run, `LLM_PROVIDER=none`, `ENABLE_SPAN_VECTORS=false`,
`ENABLE_TELEMETRY=false`, `EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`.

These are **Full-dataset retrieval evaluation** results under an adapted
retrieval-only protocol (`--no-qa`, shared-depth ranking at `requested_k=20`,
cutoffs `1,5,10,20`, batch `128`, token budgets `512/1024/2048/4096/8192`). They
are **not** official QA answer accuracy and not official BEIR/MTEB leaderboard
submissions. See [`docs/benchmarks/METHODOLOGY.md`](../../benchmarks/METHODOLOGY.md)
for dataset pins, adaptations and limitations, and
[`docs/benchmarks.md`](../../benchmarks.md) for the generated publication.

## Category B — native HippocampAI (retrieval-only adapted)

- `longmemeval_full_engine_metrics.json` / `.md` / `.raw.json.gz`
- `locomo_full_engine_metrics.json` / `.md` / `.raw.json.gz`
- `beir_scifact_hippocampai_metrics.json` / `.md` / `.raw.json.gz`
- `additional_beir/beir_nfcorpus_hippocampai_metrics.json` / `.md` / `.raw.json.gz`
- `repeats/longmemeval_full_engine_r2_*`, `repeats/locomo_full_engine_r2_*`
  (independent clean-state repeat runs)

## Category A — controlled BM25 sparse baselines (same commit, separate track)

- `baselines/longmemeval_bm25_session_*`
- `baselines/locomo_bm25_turn_*`
- `baselines/beir_scifact_bm25_*`
- `additional_beir/beir_nfcorpus_bm25_*`

## Category E — MemoryAgentBench Conflict Resolution diagnostic

- `memoryagentbench/mab_conflict_resolution_hippocampai_*`
  (retrieval-only diagnostic; retrieval evidence metrics `unevaluated` because
  upstream exports have no per-chunk gold labels; QA blocked)
- `memoryagentbench/mab_conflict_resolution_bm25_*` (same diagnostic scope)

## Provenance, uncertainty and reproducibility

- `commands.json` — sanitized exact argv, non-secret environment, dependency
  versions, hardware and dataset pins (local absolute paths replaced by `$REPO`,
  `$DATA_DIR`, `$OUT_DIR`, `$TMP` placeholders)
- `p99_latency.json` — P50/P95/P99 recomputed from packaged raw per-question
  latencies and checksum-verified
- `variability.json` — two independent clean-state full runs for LongMemEval-S
  and LoCoMo (run 1 / run 2, delta, stdev, range)
- `blocked/*.json` — availability/blocked status artifacts (no fabricated
  scores); official QA, LongMemEval-M, competitors and external suites remain
  blocked

Generated detailed, gate, variability and blocked tables are produced from
[`bench/benchmark_manifest.json`](../../../bench/benchmark_manifest.json) by
[`bench/generate_readme_charts.py`](../../../bench/generate_readme_charts.py).
CI runs `python -m bench.generate_readme_charts --check` to fail stale charts,
CSV data, provenance or generated tables.

Note: raw and metric artifact provenance fields were measured locally; local
absolute path strings were replaced with `$TMP`/`$REPO` placeholders without
changing metric values or result rows. Checksums in `p99_latency.json` match the
sanitized artifacts; generated assets, tables and manifests contain only
repository-relative paths.
