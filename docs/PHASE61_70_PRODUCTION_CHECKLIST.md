# Phases 61–70 production optimization and benchmark certification

Base: latest `main` at `5465e00` (includes merged PR #108 `96c3ec5` and PR #111 `46b8dc1`).
Branch stack:
- Phase 61 recovery PR #112: `phase61-recover-pr109-changes` (cherry-picks `645d1f2` + `515eaf8` + security CI fix `f7782f6` on latest main; preserves PR #111).
- Phase 62–70 working branch: `phase62-70-production-optimization`.

Status vocabulary: NOT STARTED, IN PROGRESS, IMPLEMENTED, TESTED, MEASURED, PASS, FAIL, BLOCKED.

| Phase / task | Status | Root cause / change | Files | Tests / evidence | Commit | Remaining / blocker |
| --- | --- | --- | --- | --- | --- | --- |
| 61 Recover missing PR #109 changes | IMPLEMENTED / TESTED | #109 merged into #108 feature branch after #108 merged; main lacked benchmark integrity + certification files; gitleaks false positives blocked security CI | Cherry-picked PR #109 commits; added verified `.gitleaksignore` fingerprints + explicit ignore path; split fake test fixture string | 44 targeted tests pass; PR #111 diff empty; gitleaks local no leaks; PR #112 | `645d1f2`, `515eaf8`, `f7782f6` (PR #112 `5abb117`) | PR #112 remote security run not confirmed yet |
| 62 Benchmark integrity | IMPLEMENTED / TESTED | Swallowed failures/protocol mislabels; incomplete provenance/gates/artifact publishing | `bench/eval/{provenance,check_gates,quality_gates.json,harness,run_eval,run_beir}.py`, `.github/workflows/{nightly-benchmarks,benchmark-gates}.yml`, `tests/test_phase62_benchmark_integrity.py` | 66 targeted tests pass incl. eval/gates; explicit provenance (config sha/dataset version+revision/model/deps/hardware/git), evaluation classes, finite/denominator/QA/failure/coverage gates, always-run artifact steps | `2c40f23` | Remote nightly/benchmark-gate runs pending push |
| 63 Span indexing performance/correctness | IMPLEMENTED / TESTED / MEASURED | Severe span-path latency/context regression from synchronous rebuilds/small writes | `hierarchy/{span_index,span_index_state}.py`, `retrieval/retriever.py`, `vector/qdrant_store.py`, `tests/test_phase63_span_performance_correctness.py` | 6 tests pass; bulk outbox/delete/upsert/count batching; parent version/text digest validation; generation fencing; evidence-preserving preferred spans; disabled vs qdrant vs sqlite LME10 diagnostic: qdrant P50/P95 127.8/191.9ms (was 6202/6603ms), sqlite 86.8/163.9ms, quality same as disabled; ingestion 13.8–15.7 vs 101.6 rec/s; span vectors remain `ENABLE_SPAN_VECTORS=false` default | `16ea702` | Span vectors still disabled; full span-enabled scale certification blocked |
| 64 Multi-hop retrieval intelligence | IMPLEMENTED / TESTED / MEASURED | LoCoMo multi-hop 0.358, overall 0.606; weak entity aliases/temporal matching/decomposition | `retrieval/{query_plan,retriever}.py`, `config.py`, `core/contracts.py`, `client.py`, `services/memory_service.py`, `tests/test_phase64_retrieval_intelligence.py` | 3 tests + 66 targeted pass; adaptive uncertainty-gated rerank escalation (12 extra, max 32, deadline-aware); fuzzy/punctuation aliases; ISO date matching; comparison entity-focus variants; full LoCoMo R@5 0.6054→0.6124, R@20 0.6799→0.6893, complete@5 0.5611→0.5682, multi-hop 0.3580→0.3688, P50/P95 48.0/63.5→55.3/72.1ms, ingestion 253.2→245.0 rec/s; negative facet/weight/context-expansion experiments reverted | `3461b5f` | LoCoMo R@5 target 0.75 / multi-hop 0.50 / P95 target still FAIL |
| 65 Lifecycle intelligence | IMPLEMENTED / TESTED | Dedup self-delete, conflict polarity, TMS/belief updates, bitemporal isolation, deletion/export gaps | `pipeline/{dedup,truth_maintenance,conflict_resolution,lineage}.py`, `consistency/*`, `storage/bitemporal_store.py`, `feedback/feedback_manager.py`, `client.py`, `services/memory_service.py`, `retention/policies.py`, `tests/test_phase65_lifecycle_correctness.py` | 13 tests + broad lifecycle suites pass; dedup survivor-safe, conflict word-boundary/polarity, TMS update cleanup/forget, bitemporal as-of user isolation, lifecycle purge namespaces, hard-forget tombstone escalation, client resurrection rejection, user export/forget, safe access tracking | `7eb1521` | Remaining audit gaps documented: connected-orphan graph component cleanup, true append-only bitemporal history (as-of desired state implemented), repeated importance-decay compounding, some procedural/episodic nuances |
| 66 Industry benchmarks | IMPLEMENTED / TESTED / PARTIAL BLOCKED | Incomplete protocol verification, resource/cost accounting, missing categories | `bench/eval/{harness,run_eval,run_beir,datasets,protocols}.py`, `docs/PHASE66_BENCHMARK_PROTOCOLS.md`, `tests/test_phase66_benchmark_protocols_metrics.py` | Tests pass; resource (peak RSS/CPU/wall) + measured token/cost metrics + CSV scopes; protocol registry verified; full BEIR SciFact BM25 5,183 docs/300 q (R@5 0.7226, nDCG@10 0.6645) with resources/costs; MemoryAgentBench local parquet loaders verified (8 rows/100q, 6/200q; evidence labels absent upstream) | `ea612a7` | QA judge unavailable; LongMemEval-M BLOCKED; MemoryAgentBench official QA/BEIR leaderboard evaluators/RULER scoring blocked |
| 67 Competitor evaluation | IMPLEMENTED / TESTED / BLOCKED external | Need version-pinned adapters/probes; unavailable engines must be explicit blocked not mocked | `bench/eval/engines/{registry,blocked,mem0,zep,langgraph,graphiti}.py`, `docs/PHASE67_COMPETITOR_READINESS.md`, `tests/test_phase67_competitor_adapters.py` | 11 tests + eval tests pass; `python -m bench.eval.engines status\|protocol`; Mem0/Zep/LangGraph/Graphiti pinned; Letta/MemOS/Cognee/Supermemory blocked; all optional competitors BLOCKED locally | `8864e62` | Packages/credentials/hosted services unavailable; no competitor scores claimed |
| 68 Performance engineering | IMPLEMENTED / TESTED / MEASURED / BLOCKED stretch | Scale/concurrency profiling to 1K–10M with honest stretch blockers | `bench/phase68_profile.py`, `docs/benchmarks/phase62-70-certification/scale/phase68_profile.json`, `docs/PHASE68_SCALE_CONCURRENCY.md`, `tests/test_phase68_scale_concurrency.py` | Artifact + tests; 1K/10K/100K cached P50/P95 2.45/2.82, 4.19/5.23, 22.50/26.10ms; QPS 395.8/235.0/43.9; 100K first-build P95 366.6ms, peak RSS 708.6MB; concurrency 1/10/50/100: 0 errors/isolation failures, P50 3.91/37.49/190.37/381.12ms, QPS flat ~252–260 | `6e373cd`, `de6c4d6` | 1M/10M BLOCKED local memory/time; real HTTP k6/Locust load tests BLOCKED (no k6/Locust/seeded API); Python GIL saturation limitation documented |
| 69 Production reliability/deployment | IMPLEMENTED / TESTED / PARTIAL | Outage fallback, cache/backpressure, OTel metrics, crash/backup, dependency audit | `retrieval/retriever.py`, `services/memory_service.py`, `telemetry_export.py`, `client.py`, `tests/test_phase69_reliability_operations.py`, `docs/PHASE69_RELIABILITY.md` | 13 tests + 62 targeted pass; Qdrant→lexical degraded recall; Redis startup fallback/strict error/mid-flight outage cache bypass; PG auth degraded/fail-closed; bounded span scheduler & job queue; mutation store restart durability; backup checksum rejection; OTLP metric conversion/export with redaction/finite/zero/failure labels/dependency-free fallback; actionlint, zizmor, gitleaks git clean; clean locked runtime pip-audit 0 unallowlisted vulns | `6b8cc05` | Docker/trivy/go absent locally (Compose/container scan delegated to CI); live OTLP collector/real-service fault drills not run locally; dev-only pytest/pillow audit advisories documented |
| 70 Final certification/PR delivery | IMPLEMENTED / TESTED / MEASURED / PARTIAL | Full validation, clean benchmarks, auditable report/charts/PR | `docs/benchmarks/phase62-70-certification/*`, `docs/PHASE62_70_CERTIFICATION.md`, `docs/assets/charts/*`, README, CHANGELOG, `docs/MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md`, `bench/generate_readme_charts.py` | Clean `6965dc825d84227892bb9e33879324d7d8f29e31` (`dirty=False`) full LME/LoCoMo/BEIR native + fresh BM25 baselines, artifacts/dashboard/gates/README charts; full unit suite `1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`; ruff clean; mypy Success: no issues found in 256 source files; actionlint/zizmor clean; gitleaks history clean; clean runtime pip-audit 0 vulns; local/remote blockers explicit | `6965dc8` + docs commit | PR #112/stacked PR remote CI/Sonar/CodeQL/branch-protection confirmation pending; external blockers unchanged |

## Final clean-commit acceptance summary (`6965dc825d84227892bb9e33879324d7d8f29e31`, `dirty=False`)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | BEIR SciFact full native | Status |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | **0.9512** (PASS >=0.95) | **0.6117** (FAIL >=0.75; multi-hop **0.3706** FAIL >=0.50) | **0.7329** | mixed |
| Recall@20 | **0.9914** (PASS >=0.99) | **0.6894** | **0.8602** | measured |
| nDCG@10 | 0.9267 | 0.5593 | **0.6776** | adapted protocol |
| Complete evidence@5 | **0.9085** (PASS >=0.90) | **0.5682** | 0.7100 | mixed |
| Complete session@5 | **0.8915** (FAIL >=0.92) | **0.7998** | — | FAIL target |
| Complete returned-evidence@5 | **0.6191** (FAIL >=0.90) | **0.5682** | — | FAIL target |
| Mean context tokens | **4216.6** (FAIL <=4096) | **495.7** | 5929.5 | FAIL LME target |
| P50 / P95 ms | **91.3 / 139.1** (FAIL <=100) | **56.9 / 75.6** (FAIL <=50) | **149.5 / 207.4** | FAIL latency targets |
| Ingestion rec/s | **77.5** (FAIL >=100) | **243.7** (FAIL >=250) | **21.4** | FAIL throughput targets |
| Failed queries / samples | **0/0** | **0/0** | **0/0** | PASS |
| Evaluation class | full_certification | full_certification | full_certification | provenance complete |

Same-commit Track A BM25 controls (separate track): LongMemEval R@5
0.9180, P95 9.2 ms, 5573.9 rec/s; LoCoMo R@5
0.4853, P95 5.4 ms, 218961.2 rec/s; BEIR
SciFact R@5 0.7226, nDCG@10 0.6645. Engine recall beats
sparse control on memory benchmarks (and native BEIR full is R@5 0.7329,
nDCG@10 0.6776 vs BM25 0.6645, still below historical
dense/hybrid controls) while latency/ingestion remains higher; all figures are
reported honestly from the clean run.

Gates: LongMemEval full `threshold-not-met`; LoCoMo full `threshold-not-met`;
BEIR SciFact BM25 required `PASS`; BEIR SciFact native
`PASS`.

Validation: `1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`; ruff/mypy/actionlint/zizmor/gitleaks clean;
clean locked runtime pip-audit 0 unallowlisted vulnerabilities. Remaining
failures/blockers (QA judge, LongMemEval-M, MemoryAgentBench QA, BEIR
leaderboard/RULER, competitors, 1M–10M/HTTP load, Docker/trivy, remote
CI/CodeQL/Sonar/branch protection) remain explicit; no fabricated claims.
