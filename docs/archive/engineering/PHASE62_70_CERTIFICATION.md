# Phases 61–70 — production optimization, benchmark integrity and certification

Base: latest `main` at `5465e00` (includes merged PR #108 and PR #111).
Branch stack:
- Phase 61 recovery PR #112: `phase61-recover-pr109-changes` (cherry-picks PR #109 changes `645d1f2` + `515eaf8`, plus security CI gitleaks false-positive fix `f7782f6`; preserves PR #111).
- Phase 62–70 working branch: `phase62-70-production-optimization`.

All final benchmark artifacts under
[`docs/benchmarks/phase62-70-certification/`](../benchmarks/phase62-70-certification/README.md)
were produced on clean commit `6965dc825d84227892bb9e33879324d7d8f29e31` (`dirty=False`) with retrieval-only
`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`,
`CACHE_BACKEND=local`, balanced defaults, batch 128, disposable local Qdrant on
`127.0.0.1:6333`, Apple M2 Pro host. Tracks A/B, evaluation classes and
protocols are kept separate and never merged into a single leaderboard.

## Final clean-commit benchmark results

| Metric | LongMemEval-S full 500 (session) | LoCoMo full 1,986 (turn) | BEIR SciFact full 5,183 docs / 300 q (native) |
| --- | ---: | ---: | ---: |
| Recall@5 | **0.9512** | **0.6117** (multi-hop **0.3706**) | **0.7329** |
| Recall@20 | **0.9914** | **0.6894** | **0.8602** |
| nDCG@10 | 0.9267 | 0.5593 | **0.6776** |
| Complete evidence@5 | **0.9085** | **0.5682** | 0.7100 |
| Complete session@5 | **0.8915** | **0.7998** | — |
| Complete returned-evidence@5 | **0.6191** | **0.5682** | — |
| Mean context tokens | **4216.6** | **495.7** | 5929.5 |
| P50 / P95 latency ms | **91.3 / 139.1** | **56.9 / 75.6** | **149.5 / 207.4** |
| Ingestion rec/s | **77.5** | **243.7** | **21.4** |
| Failed queries / samples | **0/0** | **0/0** | **0/0** |
| Evaluation class | full_certification | full_certification | full_certification |

Target status: LongMemEval Recall@5 ≥0.95 PASS, Recall@20 ≥0.99 PASS, complete
evidence@5 ≥0.90 PASS, complete session@5 ≥0.92 FAIL, complete
returned-evidence@5 ≥0.90 FAIL, mean context tokens ≤4096 FAIL (4216.6),
P95 ≤100 ms FAIL (139.1), ingestion ≥100 rec/s FAIL (77.5).
LoCoMo overall R@5 ≥0.75 FAIL, multi-hop R@5 ≥0.50 FAIL, P95 ≤50 ms FAIL
(75.6), ingestion ≥250 rec/s FAIL (243.7). BEIR SciFact
native adapted protocol passes its optional thresholds and is not an official
BEIR leaderboard submission. Gate artifacts record `threshold-not-met` for the
two full memory-benchmark gates rather than hiding misses.

Same-commit Track A controlled BM25 baselines (kept separate):

| Dataset | Recall@5 | Recall@20 | nDCG@10 | P50 / P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S BM25 (session) | 0.9180 | 0.9809 | 0.8928 | 8.5 / 9.2 | 5573.9 |
| LoCoMo BM25 (turn) | 0.4853 | 0.6358 | 0.4232 | 4.5 / 5.4 | 218961.2 |
| BEIR SciFact BM25 (document) | 0.7226 | 0.8259 | 0.6645 | 168.2 / 176.5 | 39820.6 |

## Phase 61 — recovery of PR #109 and security CI repair

PR #109 was merged into the PR #108 feature branch after #108 had already
merged to `main`, leaving `bench/eval` integrity/certification files missing.
PR #112 (`phase61-recover-pr109-changes`) cherry-picks `645d1f2` and `515eaf8`
onto latest `main` `5465e00`; PR #111's changes remain intact (`git diff main
...` for PR #111 files is empty). Security workflow run `52296746722` failed
because gitleaks flagged verified non-secret documentation/test/benchmark
placeholders (`chars_div_4_estimate`, `context_token_counting`, fake `sk-live`
test fixture, historical placeholder keys). Fixed with verified commit/line
fingerprints in `.gitleaksignore`, source changes avoiding new findings, and
explicit `--gitleaks-ignore-path .gitleaksignore` in
`.github/workflows/security.yml`. Local `gitleaks git --redact` reports no leaks.

## Phase 62 — benchmark integrity, provenance and strict gates (`2c40f23`)

- Provenance now requires dataset version/revision/SHA-256, config SHA-256,
  model identities/revisions, dependency versions, hardware and git
  commit/dirty fields; evaluation classes explicitly separate
  `synthetic_smoke_test`, `smoke_test`, `diagnostic_ablation` and
  `full_certification`.
- Gates reject NaN/Inf, missing/invalid denominators, missing QA accounting,
  failed queries/samples, stale/incomplete provenance and nested category metric
  paths; LoCoMo/BEIR full gates scored via nested `by_category` metrics.
- Harness/CI publish failure artifacts even on failure; nightly benchmark and
  gate workflow steps run with `if: always()` and fail CI on failed gates (no
  shell `|| echo` swallowing).
- Tests: `tests/test_phase62_benchmark_integrity.py` plus eval/gate suites
  (66 targeted passed).

## Phase 63 — span indexing performance and correctness (`16ea702`)

- Bulk per-scope Qdrant child-span delete/upsert/count batching, batch outbox
  completion/failure tracking, superseded outbox rows never resurrected, bulk
  stale-span cleanup for inactive/single-span updates, parent version/text
  digest validation, quarantine-safe count verification, evidence-preserving
  preferred span packing/expansion, configurable span query limits.
- 10-sample LongMemEval ablation (`p63b-ablation`): previous first-query rebuild
  penalty eliminated; Qdrant span path P50/P95 dropped from ~6202/6603 ms to
  ~127.8/191.9 ms (SQLite legacy ~86.8/163.9 ms); retrieval quality matched the
  disabled path; ingestion was ~13.8–15.7 rec/s vs ~101.6 rec/s disabled.
  Because span vectors still provide no meaningful retrieval gain and add large
  ingestion/latency cost, `ENABLE_SPAN_VECTORS=false` remains the default and
  full span-enabled certification is not claimed.
- Tests: `tests/test_phase63_span_performance_correctness.py` (6 passed).

## Phase 64 — multi-hop retrieval intelligence (`3461b5f`)

- Implemented adaptive uncertainty-gated rerank escalation (12 extra
  candidates, max 32, deadline-aware), entity alias fuzzy/punctuation
  normalization, ISO date temporal matching and comparison entity-focus query
  variants; config/contracts/client/service env wiring.
- Ablations rejected larger always-expand rerank budget (`cap32` had +R@5 but
  worse P95 ~93.1 ms), negative aggregation-session diversity, neighbor
  injection, context expansion and facet-expansion defaults; they were reverted
  or kept disabled.
- Phase 64 controlled LoCoMo turn-mode experiment: baseline R@5 0.6054 →
  0.6124, R@20 0.6799 → 0.6893, complete evidence@5 0.5611 → 0.5682, multi-hop
  0.3580 → 0.3688; single-hop 0.7109, temporal 0.694; P50/P95 48.0/63.5 →
  55.3/72.1 ms (915 escalated queries, 1 timeout); ingestion 253.2 → 245.0
  rec/s. The final clean Phase 70 rerun in the table above measured R@5
  0.6117, multi-hop 0.3706, P50/P95
  56.9/75.6 ms and ingestion 243.7 rec/s.
  Targets remain **FAIL** for overall 0.75, multi-hop 0.50, P95 ≤50 ms and
  ingestion ≥250 rec/s.
- Tests: `tests/test_phase64_retrieval_intelligence.py` (3 tests + 66 targeted).

## Phase 65 — lifecycle correctness (`7eb1521`)

- Dedup self-match fix/survivor-safe deletion; conflict word-boundary and
  polarity fixes; TMS knowledge-update winner active, duplicate cleanup, forget
  beliefs/justifications/support; bitemporal exact filters/user isolation/as-of
  reconstruction/valid-time; lifecycle purge namespaces and scoped content
  verification; service raw soft-deleted/retracted delete and hard-forget
  tombstone escalation; client resurrection rejection, targeted access tracking,
  soft-delete restore span payload; feedback stale-cache clearing/validator;
  retention async utility/novelty parity; service hierarchy attachment;
  user-level `export_user_data`/`forget_user_data` across client/service.
- Tests: `tests/test_phase65_lifecycle_correctness.py` (13 passed) plus broad
  lifecycle suites passed.
- Honest remaining audit gaps: connected-orphan graph component cleanup, true
  append-only bitemporal payload history (implemented as-of desired state via
  `superseded_at` reconstruction), repeated importance-decay compounding, and
  some procedural/episodic nuances are not fully implemented.

## Phase 66 — industry protocol verification and metric completeness (`ea612a7`)

- `EvalReport` now records process resources (peak RSS/CPU/wall), measured
  ingestion/context/QA-answer token totals, pricing status and optional proxy
  USD cost only when `BENCH_COST_INPUT_PER_MILLION_USD` /
  `BENCH_COST_OUTPUT_PER_MILLION_USD` are configured; markdown and CSV include
  resource/cost scopes.
- `bench/eval/protocols.py` status registry verified LongMemEval, LoCoMo, BEIR,
  MemoryAgentBench, LongMemEval-M and RULER. Full BEIR SciFact BM25 verified
  5,183 docs/300 queries; MemoryAgentBench local parquet loader verified 8
  rows/100 questions and 6 rows/200 questions (evidence labels absent upstream).
- Full evidence in [`PHASE66_BENCHMARK_PROTOCOLS.md`](PHASE66_BENCHMARK_PROTOCOLS.md);
  tests in `tests/test_phase66_benchmark_protocols_metrics.py`.
- Blocked: QA judge/answer LLM credentials/runtime unavailable; LongMemEval-M
  dataset/script unavailable; official MemoryAgentBench QA, BEIR leaderboard
  evaluators and RULER generation scoring unavailable; no fabricated QA scores.

## Phase 67 — competitor readiness (`8864e62`)

- Added version-pinned Mem0/Zep/LangGraph/Graphiti adapter definitions and
  explicit blocked adapters for Letta/MemOS/Cognee/Supermemory; registry exposes
  `python -m bench.eval.engines status|protocol`; unavailable engines fail
  explicitly with reproduction prerequisites, never mocked.
- Local snapshot: all optional competitor engines **BLOCKED**
  (`blocked_unverified`) due missing packages/credentials/services. No
  competitor benchmark scores are claimed. Evidence:
  [`PHASE67_COMPETITOR_READINESS.md`](PHASE67_COMPETITOR_READINESS.md),
  `tests/test_phase67_competitor_adapters.py`.

## Phase 68 — scale and concurrency profiling (`6e373cd`, `de6c4d6`)

- 1K/10K/100K microbenchmark: cached P50/P95 2.45/2.82, 4.19/5.23,
  22.50/26.10 ms; QPS 395.8/235.0/43.9; 100K first-build P95 366.6 ms; peak RSS
  708.6 MB; tenant isolation passed.
- Concurrency 1/10/50/100 on 10K docs: 0 errors/isolation failures; P50
  3.91/37.49/190.37/381.12 ms; QPS ~252–260 flat (Python/GIL saturation
  limitation documented honestly).
- 1M–10M tiers and real HTTP k6/Locust runs are explicitly **BLOCKED** locally
  (memory/time budget; no k6/Locust/seeded API service); no estimates.
- Evidence: [`PHASE68_SCALE_CONCURRENCY.md`](PHASE68_SCALE_CONCURRENCY.md),
  `docs/benchmarks/phase62-70-certification/scale/phase68_profile.json`,
  `tests/test_phase68_scale_concurrency.py`.

## Phase 69 — production reliability, outage recovery and OTel metrics (`6b8cc05`)

- Qdrant vector/lexical/hydration/graph failures degrade instead of crashing
  recall (lexical fallback still returns results; all-backend failure returns
  empty).
- Redis outage at startup honors `auto` fallback / strict `redis` failure;
  mid-flight cache outage in `MemoryManagementService` continues
  create/get/recall/update/delete against Qdrant + durable stores with
  process-local BM25 version fallback and one warning per outage.
- PostgreSQL auth runtime degrades when auth disabled and fails closed when
  required; deployment profile validation rejects distributed misconfigurations.
- Bounded span sync scheduler priority queue/coalescing/drop policy and durable
  SQLite job queue crash recovery/fencing/backoff/dead-letter/requeue verified.
- SQLite mutation store restart durability/idempotent replay/no generation bump;
  corrupted backup restore rejected without touching live DB.
- Added Prometheus→OTLP/HTTP JSON metrics export
  (`prometheus_text_to_otlp_metrics`, `export_metrics_otlp`,
  `MemoryClient.export_metrics_otlp`) with `prometheus_client` parser +
  dependency-free fallback, finite/zero/failure-label handling and shared
  secret redaction; OTLP collector not configured locally (mock transport test;
  live collector validation follow-up).
- Security/dependency checks: actionlint clean; zizmor offline no findings;
  `gitleaks git --redact --gitleaks-ignore-path .gitleaksignore .` no leaks;
  clean locked runtime audit (122 dependencies) 0 unallowlisted
  vulnerabilities; `uv lock --check` consistent. Docker/trivy/go unavailable
  locally, so Compose runtime/container scan remain CI/environment blockers.
- Evidence: [`PHASE69_RELIABILITY.md`](PHASE69_RELIABILITY.md),
  `tests/test_phase69_reliability_operations.py` (13 passed; 62 targeted).

## Phase 70 — final validation and delivery

Final local validation on the branch:
- Full unit/regression suite: `1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`.
- `ruff check .`: All checks passed!; `mypy src --ignore-missing-imports`: Success: no issues found in 256 source files.
- `actionlint -color`: clean; `zizmor --offline .github/workflows`: no findings;
  `gitleaks git ...`: no leaks found across full local history (~64 MB); clean runtime `pip-audit`:
  0 unallowlisted vulnerabilities (122 locked runtime dependencies).
- Clean benchmark run on `6965dc825d84227892bb9e33879324d7d8f29e31` (`dirty=False`): artifacts,
  dashboard, gates and README charts refreshed from measured EvalReport JSON;
  raw per-question results compressed under `*.raw.json.gz`; baseline Track A
  reports kept in `baselines/`; dashboard keeps classes/tracks separate.
- Gate status: LongMemEval full `threshold-not-met` (complete session@5 and
  complete returned-evidence@5 targets missed); LoCoMo full `threshold-not-met`
  (overall/multi-hop targets missed); BEIR SciFact BM25 required gate
  `PASS`; BEIR SciFact native full `PASS`.
- Blockers carried honestly: QA judge LLM, LongMemEval-M, MemoryAgentBench QA,
  official BEIR leaderboard evaluators/RULER, real competitor runs (packages/
  credentials/services absent), 1M–10M scale and HTTP load tests, Docker/trivy
  local execution and remote CI/branch-protection/Sonar/CodeQL confirmations.
  No unmeasured result is claimed.

## Reproduce

```bash
# Benchmarks (clean tree; isolated collections/state; retrieval-only)
QDRANT_URL=http://127.0.0.1:6333 LLM_PROVIDER=none ALLOW_CLOUD=false \
ENABLE_TELEMETRY=false ENABLE_SPAN_VECTORS=false CACHE_BACKEND=local \
USER_AUTH_ENABLED=false \
.venv/bin/python -m bench.eval.run_eval --dataset locomo \
  --path <locomo.json> --engine hippocampai --no-qa --cutoffs 1,5,10,20 \
  --stats-samples 1000 --ingest-batch-size 128 --ingest-mode turn \
  --result-label adapted --fairness-track B_native_memory_engine \
  --evaluation-class full_certification --output /tmp/run
# Repeat for longmemeval (session) and bench.eval.run_beir (scifact native/BM25).

# Validation
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy src --ignore-missing-imports
.venv/bin/python -m pytest tests/ -m "not integration and not benchmark" -x --timeout=60 -q
```
