# Phase 60 clean-commit certification artifacts

Actual-dataset retrieval-only runs on clean commit `66fa60456ae36066dfdb31a2b9ad2e1df91ea6ad`
(`git dirty=False` recorded in every report), balanced defaults,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, `LLM_PROVIDER=none`,
`--no-qa`, batch 128, disposable local Qdrant/Redis, Apple M-series with reranker
auto-selected `mps:0`. These supersede neither historical artifacts nor blocked
suites; they are the Phase 58–60 evidence set.

## Engine reports (Track B native HippocampAI, label `adapted`)

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `dashboard/dashboard.json` / `dashboard.csv` / `dashboard_categories.csv` / `dashboard.md`
- `gates/longmemeval_full_gate.json` / `.md` / `longmemeval_full_gate_status.json` /
  `longmemeval_full_gate_summary.md` — strict quality gate yields explicit
  `threshold-not-met` (complete-session@5 0.8915 < 0.92; complete-returned-evidence@5
  0.6149 < 0.90). It is **not** swallowed.
- `gates/beir_scifact_slice_gate.json` — required native BEIR SciFact slice gate
  passes locally (Recall@5 0.75, nDCG@10 0.6577).

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | Target / status |
| --- | ---: | ---: | --- |
| Recall@5 | **0.9529** | **0.6066** (multi-hop **0.3581**) | LME PASS ≥0.95; LoCoMo FAIL ≥0.75 / multi-hop FAIL ≥0.50 |
| Recall@20 | **0.9925** | **0.6785** | LME PASS ≥0.99 |
| Complete evidence@5 | **0.9085** | **0.5631** | LME PASS ≥0.90 |
| Complete session@5 | **0.8915** | **0.7963** | LME FAIL ≥0.92 |
| Complete returned-evidence@5 | **0.6149** | **0.5631** | LME FAIL separate ≥0.90 (up from 0.4468 in Phase 38) |
| Mean context tokens | **3947.9** | **490.5** | LME PASS ≤4,096 |
| P50/P95 ms | **78.1 / 203.8** | **47.3 / 61.7** | LME P95 FAIL ≤100; LoCoMo P95 FAIL ≤50 |
| Ingestion rec/s | **101.8** | **256.9** | LME PASS ≥100 (first clean stable ≥100 run); LoCoMo PASS ≥250 |
| Failed queries / samples | **0 / 0** | **0 / 0** | PASS |

Comparison to Phase 38 clean (`9a8714c`): LongMemEval returned-evidence
completeness improved **0.4468 → 0.6149 (+16.8 pts)**, P95 218.2 → 203.8 ms,
ingestion 97.9 → 101.8 rec/s, Recall@5 0.9522 → 0.9529. LoCoMo changed
non-materially (Recall@5 0.6103 → 0.6066, multi-hop flat 0.3580 → 0.3581,
P50 49.8 → 47.3 ms, P95 61.2 → 61.7 ms, ingestion 250.7 → 256.9 rec/s).
Remaining target misses are **not** hidden.

## Controlled baselines / competitor-validation references

- `baselines/longmemeval_bm25_session_*` and `baselines/locomo_bm25_turn_*`:
  fresh Track A controlled sparse BM25 baselines run on the same commit/datasets
  (`LongMemEval Recall@5 0.9180 / P95 9.1 ms / ingestion 5586 rec/s`;
  `LoCoMo Recall@5 0.4853 / P95 5.2 ms / ingestion 224126 rec/s`). Native
  HippocampAI wins recall on both but loses latency/throughput to in-memory
  sparse BM25; tracks are separate and never merged.
- Historical Phase 26 full BEIR SciFact controls under
  `../phase26-certification/artifacts/`: BM25 nDCG@10 0.6645, dense Qdrant
  0.7200, dense+sparse hybrid 0.7199, native HippocampAI Phase 26 0.6458
  (native did not beat dense/hybrid controls on BEIR; reported honestly).
- Competitor native adapters (Mem0 OSS, Zep Cloud, LangGraph Store, Graphiti) are
  present but require unavailable packages/credentials/services; Letta, MemOS,
  Cognee, Supermemory have no verified local adapter. No matched competitor run
  is claimed. Exact environment prerequisites are listed in the Phase 46–60
  narrative and progress report.

## Span-index diagnostics (small workload; not certification)

- `span_ablation/lme10_{disabled,qdrant,sqlite}_*`: 10-sample LongMemEval
  exploratory diagnostic with span sync forced synchronous. Disabled: R@5 1.0,
  returned complete@5 0.80, context 3698.3 tok, P50/P95 66.5/177.8 ms, ingestion
  104.7 rec/s. Qdrant span path: R@5 1.0 but returned complete@5 0.20, context
  951.7 tok, P50/P95 6202/6603 ms, ingestion 12.6 rec/s. Legacy SQLite path:
  same quality/context regression, P50/P95 80.7/1587.7 ms, ingestion 15.9 rec/s.
  This verifies generation/index plumbing works end-to-end but reveals serious
  span-path efficiency/context-truncation regressions; hence span vectors remain
  disabled by default (`ENABLE_SPAN_VECTORS=false`) and full span-enabled
  certification is **not** claimed/pending.
- `scale/synthetic_{1k,10k}.json`: labelled synthetic local microbenchmark
  (in-memory tenant-isolated lexical path; not an actual-dataset certification):
  1K docs cached query P95 2.09 ms / 518 qps; 10K docs P95 3.71 ms / 297 qps.
  100K/1M/10M and concurrency 128–256 were not run (local capacity/time);
  dedicated remote/manual workflow remains the path for those tiers.

## Historical evidence preserved

Phase 26/31/35/36/37/38 artifacts under sibling directories remain unchanged.
Controlled/MPS latency diagnostics from Phase 38 remain under
`../phase38-certification/latency/`; no new full-scale latency profiling was
completed in Phase 46–60, and P95 target failure is recorded as-is.
