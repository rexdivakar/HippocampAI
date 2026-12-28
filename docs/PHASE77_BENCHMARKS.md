# Phase 77 — Benchmark certification, regression gates and metric completeness

Status: **IMPLEMENTED / TESTED / PARTIAL BLOCKED.** Actual-dataset retrieval
metrics are measured and published from clean-commit artifacts; official
answer-generation/judge QA remains **BLOCKED** locally because no answer/judge LLM
credentials or runtime are configured. No QA score is fabricated from
retrieval-only runs.

## Proposed engineering targets vs current clean-commit evidence

Artifacts: `docs/benchmarks/phase62-70-certification/` (clean benchmark commit
`6965dc8`, `dirty=False`, Apple M2 Pro 16 GB, Qdrant v1.20.4 local,
`LLM_PROVIDER=none`, balanced profile, batch 128, no span vectors). The table
shows the proposed Phase 77 targets and the measured values from the latest
full-dataset run (updated by the final Phase 80 rerun when available).

| Benchmark metric | Proposed target | Latest measured | Status |
| --- | ---: | ---: | --- |
| LongMemEval full Recall@5 | ≥ 0.97 | 0.9512 | **FAIL (unresolved)** |
| LongMemEval complete session coverage@5 | ≥ 0.95 | 0.8915 | **FAIL (unresolved)** |
| LongMemEval complete returned-evidence coverage@5 | ≥ 0.90 | 0.6191 | **FAIL (unresolved)** |
| LongMemEval P95 latency | ≤ 100 ms | 139.1 ms | **FAIL (unresolved)** |
| LongMemEval ingestion throughput | ≥ 200 rec/s | 77.5 rec/s | **FAIL (unresolved)** |
| LoCoMo full Recall@5 | ≥ 0.85 | 0.6117 | **FAIL (unresolved)** |
| LoCoMo multi-hop Recall@5 | ≥ 0.75 | 0.3706 | **FAIL (unresolved)** |
| LoCoMo P95 latency | ≤ 50 ms | 75.6 ms | **FAIL (unresolved)** |
| LoCoMo ingestion throughput | ≥ 250 rec/s | 243.7 rec/s | **FAIL (unresolved)** |

Additional metrics are kept in reports: Recall@1/5/10/20, MRR, nDCG@k,
precision, document/turn/session/returned evidence recall and completeness,
token-budget coverage, context tokens, ingestion throughput, P50/P95/P99 latency,
process resources (peak RSS/CPU/wall), measured token counts and failure
accounting. The Phase 77 harness adds P99 latency propagation into future JSON,
CSV, Markdown, CI and dashboard rows; `tests/test_phase77_benchmark_certification.py`
verifies P99 propagation. The packaged Phase 62–70 metrics artifacts predate that harness field; their
P99 is computed deterministically from the packaged clean raw per-question
`latency_ms` by `bench/p99_from_raw.py` into
`docs/benchmarks/phase62-70-certification/p99_latency.json` (P50/P95 recomputation
matches the clean metrics exactly): LongMemEval 211.6 ms, LoCoMo 133.8 ms,
BEIR SciFact native 281.7 ms. No rerun or inferred value is claimed.

## Explicit gates

`bench/eval/quality_gates.json` includes:

- Existing dataset gates: `longmemeval-full-targets`, `locomo-full-targets`,
  `beir-scifact-bm25` (required), `beir-scifact-hippocampai-full`,
  `beir-scifact-slice-hippocampai`.
- Packaged explicit gate outputs under
  `docs/benchmarks/phase62-70-certification/gates/` record
  `longmemeval_engineering_gates` and `locomo_engineering_gates` as
  `threshold-not-met` and `locomo_regression_complete_evidence` as its explicit
  status (see artifact files), never silently PASS.
- New Phase 77 proposed engineering target/regression gates:
  - `longmemeval-engineering-targets` (R@5 ≥0.97, complete session@5 ≥0.95,
    returned evidence@5 ≥0.90, P95 ≤100 ms, ingestion ≥200 rec/s).
  - `locomo-engineering-targets` (R@5 ≥0.85, multi-hop R@5 ≥0.75, P95 ≤50 ms,
    ingestion ≥250 rec/s). `locomo-full-targets` also enforces ingestion ≥250 rec/s.
  - `locomo-regression-complete-evidence` (complete evidence@5 ≥0.80, complete
    session@5 ≥0.85).

The nightly workflow now enforces every required gate with explicit
`threshold-not-met` artifacts (never swallowed): LongMemEval full + engineering
targets, LoCoMo full + engineering targets + complete-evidence regression gate,
and BEIR SciFact controlled BM25 required + native optional gates. The packaged clean-commit
artifacts remain retrieval-only adapted protocols; they are not labeled as
end-to-end answer accuracy.

## Protocols, datasets and blockers

| Protocol | Retrieval verification | Answer/judge QA status |
| --- | --- | --- |
| LongMemEval-S (500) | Full session-mode retrieval run with provenance, resources, token/context metrics and P50/P95 (P99 for new harness runs) | **BLOCKED** — answer/judge LLM credentials/runtime unavailable |
| LoCoMo (10 conversations / 1,986 QA) | Full turn-mode retrieval run, multi-hop category metrics and explicit regression gates | **BLOCKED** — answer/judge LLM unavailable |
| BEIR SciFact (5,183 docs / 300 queries) | Full native adapted run + controlled BM25 baseline; historical dense/hybrid controls | Not a QA benchmark; official leaderboard tooling not used |
| MemoryAgentBench | Local parquet loader verified (conflict/TTL rows); evidence labels absent upstream | **BLOCKED** — official competency QA requires judge LLM/configured evaluation |
| LongMemEval-M | — | **BLOCKED** — official dataset/script not available locally; pin in `bench/comparison-lock.json` before adding loader |

Dataset hashes, licenses, revisions, model revisions, dependency versions,
hardware and config SHA-256 are recorded in each report/provenance artifact; see
`docs/PHASE66_BENCHMARK_PROTOCOLS.md` and
`docs/benchmarks/phase62-70-certification/README.md` for reproduction commands.
