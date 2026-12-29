# Phase 62–70 clean-commit certification artifacts

Actual-dataset retrieval-only runs on clean commit `6965dc825d84227892bb9e33879324d7d8f29e31`
(`git dirty=False` recorded in every report), balanced defaults,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, `LLM_PROVIDER=none`,
`CACHE_BACKEND=local`, `USER_AUTH_ENABLED=false`, batch 128, disposable local
Qdrant on `127.0.0.1:6333`, Apple M2 Pro host. These are the Phase 62–70
evidence set; historical Phase 26–60 artifacts remain unchanged.

## Engine reports (Track B native HippocampAI, label `adapted`, class `full_certification`)

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `beir_scifact_hippocampai.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `dashboard/dashboard.json` / `dashboard.csv` / `dashboard_categories.csv` / `dashboard.md`
- `gates/longmemeval_full_gate.json` / `.md` / `longmemeval_full_gate_status.json` /
  `longmemeval_full_gate_summary.md`
- `gates/locomo_full_gate*` — explicit threshold-not-met (overall/multi-hop targets
  missed) rather than silent pass
- `gates/beir_scifact_bm25_gate*`, `gates/beir_scifact_hippocampai_gate*`
- `baselines/locomo_bm25_turn_*`, `baselines/longmemeval_bm25_session_*`,
  `baselines/beir_scifact_bm25_*` — same-commit Track A controlled sparse guards
- `p99_latency.json` — deterministic supplemental P50/P95/P99 latency summary
  computed from packaged clean raw results (`bench/p99_from_raw.py`; no rerun)
- `competitors/engine_status.json`, `competitors/protocol.json` — Phase 78
  availability/protocol probes (no competitor scores)
- `retrieval/phase76_profile.json` — Phase 76 deterministic pruning stub profile
- `gates/*_engineering_gate*` / `gates/locomo_regression_*` — explicit Phase 77
  proposed-target and regression gate outcomes (`threshold-not-met` when unmet)
- `scale/phase68_profile.json` — Phase 68 scale/concurrency artifact (separate
  Python in-process microbenchmark, not an end-to-end capacity certification)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | BEIR SciFact full native |
| --- | ---: | ---: | ---: |
| Recall@5 | **0.9512** | **0.6117** (multi-hop **0.3706**) | **0.7329** |
| Recall@20 | **0.9914** | **0.6894** | **0.8602** |
| nDCG@10 | 0.9267 | 0.5593 | **0.6776** |
| Complete evidence@5 | **0.9085** | **0.5682** | 0.7100 |
| Complete session@5 | **0.8915** | **0.7998** | — |
| Complete returned-evidence@5 | **0.6191** | **0.5682** | — |
| Mean context tokens | **4216.6** | **495.7** | 5929.5 |
| P50 / P95 / P99 ms | **91.3 / 139.1 / 211.6** | **56.9 / 75.6 / 133.8** | **149.5 / 207.4 / 281.7** |
| Ingestion rec/s | **77.5** | **243.7** | **21.4** |
| Failed queries / samples | **0/0** | **0/0** | **0/0** |

Target status: LongMemEval Recall@5 ≥0.95 PASS, Recall@20 ≥0.99 PASS,
complete evidence@5 ≥0.90 PASS, complete session@5 ≥0.92 FAIL, complete
returned-evidence@5 ≥0.90 FAIL, mean context tokens ≤4096 FAIL (4216.6),
P95 ≤100 ms FAIL (139.1), ingestion ≥100 rec/s FAIL (77.5).
LoCoMo overall R@5 ≥0.75 FAIL, multi-hop R@5 ≥0.50 FAIL, P95 ≤50 ms FAIL
(75.6), ingestion ≥250 rec/s FAIL (243.7). BEIR SciFact
native is an adapted memory-engine protocol (not an official BEIR leaderboard
submission) and passes its optional quality thresholds; Track A BM25 baseline
is separate. Target statuses are also explicit in `gates/` and dashboard.

QA accuracy columns are `-`/unevaluated because no answer/judge LLM is
configured; no QA score is fabricated. Competitor engines remain explicitly
`BLOCKED`/`blocked_unverified` (see `docs/PHASE67_COMPETITOR_READINESS.md`).
LongMemEval-M, MemoryAgentBench official QA, 1M–10M scale and HTTP load tests
remain blocked/documented; no unmeasured tier is interpolated.

See [`docs/PHASE62_70_CERTIFICATION.md`](../../engineering/PHASE62_70_CERTIFICATION.md),
[`PHASE66_BENCHMARK_PROTOCOLS.md`](../../engineering/PHASE66_BENCHMARK_PROTOCOLS.md),
[`PHASE67_COMPETITOR_READINESS.md`](../../engineering/PHASE67_COMPETITOR_READINESS.md),
[`PHASE68_SCALE_CONCURRENCY.md`](../../engineering/PHASE68_SCALE_CONCURRENCY.md),
[`PHASE69_RELIABILITY.md`](../../engineering/PHASE69_RELIABILITY.md), and
[`PHASE61_70_PRODUCTION_CHECKLIST.md`](../../engineering/PHASE61_70_PRODUCTION_CHECKLIST.md).
