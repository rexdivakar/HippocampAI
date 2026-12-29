# Changelog

All notable changes to HippocampAI. Dates use UTC.

## 2026-12-29 — Phases 87–98: data integrity, latency, ingestion, reliability, benchmarks, performance, load tiers, coverage and final certification

### Added / Changed
- **Phase 87 data integrity / disaster recovery** (PR #131, `c6a0e09`): cross-store
  backup consistency checks, bounded restore journals, failure injection, atomic
  batch mutations/recovery and tombstone non-resurrection tests; verifies SQLite
  lightweight path and optional PostgreSQL/Redis path without weakening durable
  mutation/outbox/fencing guarantees.
- **Phase 88 latency optimization** (PR #132, `6708566`): deferred lexical
  hydration, fast direct single-query embedding/reranker paths, batched multi-hop
  variant embeddings, nested Qdrant lifecycle payload indexes and tenant/version
  scoped sync query cache validated against live active payload state. Clean
  LoCoMo runs reached P50/P95/P99 ~34/48/80 ms and ~251–260 rec/s; LME P95 and
  ingestion targets remained unmet (reported honestly).
- **Phase 89 multi-hop retrieval** (PR #133, `e048cd5`): opt-in bounded
  temporal-chain decomposition (`MULTI_HOP_TEMPORAL_EXPANSION`), pronoun
  grounding and opt-in session neighbor candidates, with default behavior
  preserving Phase 88 baseline. LoCoMo/LME retrieval quality and multi-hop gates
  remained **FAIL** with measured ablations recorded; no thresholds weakened.
- **Phase 90 ingestion/indexing** (PR #134, `ff09d35`): exact batched harness
  token counting, overlapped `add_memories` snapshot/digest prep with single
  batched embedding, bulk fresh-append FTS5 writes with eviction fallback, reduced
  mutation-log snapshot amplification (regenerable hierarchy omitted from durable
  ledger, rebuilt deterministically), preserving batch reservation/completion,
  outbox, tombstones and Qdrant+SQLite lightweight deployment. Clean LoCoMo
  ingestion passed >=250 rec/s (251.4 then 259.6/262.2 in Phase 92); LME ingestion
  is 79.6–83.6 rec/s and remains **FAIL** vs >=200 rec/s (embedding/lifecycle/
  graph/ledger cost on local hardware), with zero lost writes/stale resurrection
  guarantees retained and PostgreSQL/Redis optional.
- **Phase 91 reliability/testing/load** (PR #135, `08cf295`): critical-path
  cache invalidation/outage, batch-write failure durable retry/replay,
  10K-document tenant/cache scale checks, and reproducible isolated real
  uvicorn API + local Qdrant/SQLite load script/artifact
  (`docs/benchmarks/phase91/loadtest_local_api_qdrant.json`: 200/200 HTTP 200
  non-empty recalls, 0 errors, 193.0 req/s, P50/P95/P99 14.7/114.6/121.6 ms,
  index lag 2.1 ms, restart recovery PASS 447.2 ms). Measured CI coverage for
  the merged commit: unit 32,720/49,738 = 65.78%, combined unit+integration
  33,819/49,738 = 67.99%; overall meaningful coverage >=85% remains **UNMET**.
  External k6/Locust and real 1M/10M tiers remain **BLOCKED** (local substitute
  explicitly not a production SLA).
- **Phase 92 benchmarks** (PR #136, `32e034e`): fresh clean-commit
  (`08cf295`, `dirty=False`) retrieval-only adapted artifacts under
  `docs/benchmarks/phase92-benchmarks/`: LongMemEval-S full 500 (×2 independent
  clean-state runs), LoCoMo full 1,986 QA (×2), BEIR SciFact full native+BM25,
  added full BEIR NFCorpus (3,633 docs/323 test q; native+BM25), and
  MemoryAgentBench Conflict Resolution diagnostic (8 rows/800 q; retrieval-only,
  QA blocked). Added 95% bootstrap CIs, two-run variability, verified P50/P95/P99
  from raw per-question latency (`p99_latency.json`), sanitized exact commands,
  dataset pins for BEIR SciFact/NFCorpus and MemoryAgentBench revision,
  blocked/availability status artifacts, manifest-generated README/docs tables
  and charts, and CI stale-metric check
  (`python -m bench.generate_readme_charts --check`). Measured results (unchanged
  gates: 17 PASS/13 FAIL): LME R@5 0.9533/R@20 0.9935/complete session@5 0.8936
  (FAIL)/P95 153.0 ms (FAIL)/ingestion 79.6 rec/s (FAIL); LoCoMo R@5 0.6178,
  multi-hop 0.3705, complete evidence@5 0.5743 (quality FAIL; P95 48.1 ms and
  ingestion 259.6 rec/s pass this run); BEIR SciFact adapted native R@5 0.7343/
  nDCG@10 0.6783 (gates PASS); BEIR NFCorpus adapted R@5 0.1215/nDCG@10 0.3220
  (informational, new dataset); MemoryAgentBench CR retrieval metrics
  unevaluated (no upstream chunk evidence labels), P95 51.8 ms/context 2883.5
  tokens/ingestion 115.6 rec/s, 0 failures. Official QA/judge accuracy,
  LongMemEval-M, competitor engine runs, full MemoryAgentBench QA/other
  competencies, official BEIR/MTEB/VectorDBBench/ANN/SWE leaderboard runs,
  and 1M/10M/k6/Locust remain **BLOCKED/PARTIAL** with no fabricated scores.
- **Phase 94 data integrity / disaster recovery** (PR #137, `87a8e95`):
  independent durable deletion ledger in a control store
  (`CONTROL_DB_PATH`/PostgreSQL `hippocampai_control` schema), backup bundle
  ledger snapshots with checksum, restore union/replay/scrub so backups cannot
  resurrect deleted memories, exclusive backup/restore write barriers
  (`WriteBarrierError`) enforced by coordinator/client, legacy v2 bundles fail
  closed/recreate, and bounded-memory streaming v3 Qdrant state digests. Tested
  with 10 unit tests and real local PostgreSQL+Qdrant integration (post-backup
  deletion replay, separate-process barrier block/release); Phase 82/87 suites
  pass. No production database touched; no 1M/10M DR drill.
- **Phase 95 cache/context correctness** (PR #138, `d3fa8a8`): durable
  cross-worker cache generations (`memory_cache_generations` SQLite/PG), sync
  and service query-cache keys include generation, restore/rollback bumps
  generation, live content-version validation of cached payloads rejects stale
  out-of-band text edits, and hard formatted-output token budgets are enforced
  across SDK/REST (HTTP 400 on oversized) and MCP (read-only
  `assemble_context`). 11 unit tests cover stale-text/concurrent cache races,
  tokenizer and fallback budgets, REST/MCP rejection; affected suites and
  docs/config/mypy/ruff clean. Tokenizer fallback is explicitly labelled.
- **Phase 96 retrieval/ingestion performance** (PR #139, `59abaf0`): exact
  batched parallel/overlapped harness token accounting, exact ingestion
  semantic/quality fast paths, lock schema/version caches, query-time SQLite
  read-connection reuse, and opt-in `RERANK_FAST_MAX_LENGTH` (default unset;
  ceiling-64 measured R@5 0.9441 regression on full LME and rejected as
  default). Clean LongMemEval default diagnostic (`a0fb14e`) kept quality R@5
  0.9533/complete evidence 0.9106/complete session 0.8936 while ingestion
  improved 79.6 -> 100.8 rec/s (+26.6%), P95 153.0 -> 143.9 ms; clean LoCoMo
  final (`76e4c1c`) P95 48.3 ms PASS, ingestion 257.2 rec/s PASS, quality
  R@5 0.6120/multi-hop 0.3651/complete evidence 0.5682 FAIL unchanged targets.
  8 unit tests; docs/config/gitleaks clean. LME engineering targets remain
  UNMET; BGE-base/ONNX/sparse/late-interaction ablations no gain/unavailable.
- **Phase 97 load generators / scale tiers** (PR #143, `2f788b8`): real local
  k6 v2.4.0 + Locust 2.49.0 runner/scripts for isolated 1K/10K/100K tiers with
  multi-tenant/multi-worker reads, cold/warm cache hit metrics, mixed CRUD,
  restart recovery and blocked 1M/10M artifacts; fixed async SQLite metadata
  pool autocommit deadlock (`auth/db.py`) found under concurrent mixed load.
  Measured 1K: cold 94.1 rps P95 78.1 ms, warm 270.5 rps P95 12.3 ms 99.45%
  cache hit, mixed 655 req 0 failures P95 200 ms, recovery 269.8 ms; 10K: cold
  89.5 rps P95 95.9 ms, warm 248.1 rps P95 17.0 ms 99.36% hit, mixed 757 req 0
  failures P95 170 ms, recovery 256.5 ms; 100K synthetic direct-Qdrant
  read-scale: warm 265.3 rps/99.7% hit, read Locust 141.3 rps 0 failures, cold
  unique P95 566.8 ms failed 300 ms threshold (recorded). 1M/10M BLOCKED; not a
  production SLA or ingestion/model-quality certification for 100K.
- **Phase 98 coverage / retrieval quality diagnosis** (PR #142,
  `FINAL_VERIFY_COMMIT`): 5 meaningful behavioral tests for collaboration,
  memory health, memory quality, memory operations and tiered storage; fixed
  `StorageTier` lexicographic ordering bug (frozen demotions misclassified as
  promotions) while keeping COLD/FROZEN demotion metadata-only so Semgrep's
  high-severity text-loss finding cannot occur, and removed Sonar
  `python:S5779` assert-in-try violation in Phase 95 concurrency test. Documented candidate-vs-ranking, deep/BGE-base ablations,
  multi-hop evidence limits and NFCorpus baseline analysis; no benchmark-specific
  logic or threshold relaxation. Combined coverage >=85% remains UNMET (Phase 91
  baseline 67.99%); LoCoMo/LME quality targets remain UNMET; official QA/judge,
  LongMemEval-M, MemoryAgentBench QA, competitor runs, sparse/late-interaction
  models and 1M/10M remain BLOCKED.
- **Phase 93 final certification**: final clean-commit verification of docs,
  config reference, manifest chart/table stale checks, targeted tests,
  lint/type checks, CI/security/integration/Core stack/Sonar/Actions pinning and
  `main` branch protection; README simplified to manifest-driven current
  results while detailed history remains in `docs/benchmarks.md` and phase
  reports. See
  [`docs/PHASE93_FINAL_CERTIFICATION.md`](docs/PHASE93_FINAL_CERTIFICATION.md).

### Security / CI
- Added verified non-secret `.gitleaksignore` fingerprints for benchmark
  token-counting provenance metadata false positives (`f2517f3` branch commit
  and squash-merge commits); gitleaks/actionlint/Zizmor/pip-audit/trivy remain
  blocking in `security.yml`.
- CI documentation validation now runs `python -m
  bench.generate_readme_charts --check` to fail stale committed benchmark
  charts/tables relative to the canonical manifest.
- All Phase 90–92 PRs merged sequentially with required checks green and no
  admin bypass; branch protection on `main` requires all CI/security contexts,
  strict up-to-date checks, linear history, enforced admins and blocks force
  pushes/deletions.

## 2026-12-28 — Phases 61–70: production optimization, benchmark integrity and honest certification

### Fixed / Security
- **Phase 61 recovery/security** (PR #112, merged): recovered PR #109
  benchmark-integrity/certification files onto latest `main` without duplicating
  PR #108 or reverting PR #111; fixed gitleaks false positives with verified
  commit/line fingerprints in `.gitleaksignore`, source fixture split, and an
  explicit `--gitleaks-ignore-path` in `.github/workflows/security.yml`.
- **Phase 62 benchmark integrity** (`2c40f23`): provenance now enforces config
  SHA-256, dataset version/revision/SHA-256, model identity/revision,
  dependency versions, hardware, git commit/dirty; evaluation classes separate
  synthetic/smoke/diagnostic/full; gates reject NaN/Inf, missing/invalid
  denominators, failures, stale/incomplete provenance and nested category metric
  paths; failure artifacts are published on every run; nightly/gate workflows no
  longer swallow failures with shell fallbacks.
- **Phase 63 span indexing** (`16ea702`): bulk per-scope Qdrant span
  delete/upsert/count batching, batch outbox completion/failure, superseded-row
  protection, stale-span cleanup, parent version/text-digest validation,
  quarantine-safe verification, evidence-preserving preferred span packing/
  expansion and configurable span query limits. 10-sample ablation eliminated
  first-query rebuild latency (Qdrant P50/P95 ~127.8/191.9 ms vs ~6202/6603 ms)
  and matched disabled retrieval quality, but ingestion stayed ~13.8–15.7 vs
  ~101.6 rec/s; `ENABLE_SPAN_VECTORS=false` remains the default and full
  span-enabled certification is not claimed.
- **Phase 64 retrieval intelligence** (`3461b5f`): adaptive uncertainty-gated
  rerank escalation (12 extra candidates, max 32, deadline-aware), entity alias
  fuzzy/punctuation normalization, ISO date temporal matching and comparison
  entity-focus variants. Ablation rejected larger always-expand rerank budgets
  (worse P95 ~93 ms), negative aggregation-session diversity, neighbor
  injection, context expansion and facet-expansion defaults.
- **Phase 65 lifecycle correctness** (`7eb1521`): dedup self-match/survivor
  safety, conflict word-boundary/polarity fixes, TMS update cleanup/forget,
  bitemporal exact filters/user isolation/as-of reconstruction, lifecycle purge
  namespaces and scoped content verification, raw soft-deleted/retracted delete
  and hard-forget tombstone escalation, resurrection rejection, targeted access
  tracking/restore payload, feedback stale-cache/no-secret validation, retention
  parity and user export/forget; 13 new lifecycle/concurrency tests plus broad
  lifecycle suites pass. Remaining gaps documented (connected-orphan graph
  components, true append-only bitemporal history, repeated decay compounding,
  some procedural/episodic nuances).
- **Phase 66 protocols/metrics** (`ea612a7`): resource (peak RSS/CPU/wall) and
  measured token/cost accounting (optional proxy USD only when explicit rates
  configured), markdown/CSV resource/cost scopes, protocol status registry for
  LongMemEval/LoCoMo/BEIR/MemoryAgentBench/LongMemEval-M/RULER; full BEIR
  SciFact BM25 5,183 docs/300 q verified; MemoryAgentBench local parquet loaders
  verified with evidence labels absent upstream.
- **Phase 67 competitor readiness** (`8864e62`): version-pinned
  Mem0/Zep/LangGraph/Graphiti definitions, explicit blocked adapters for
  Letta/MemOS/Cognee/Supermemory, `python -m bench.eval.engines status|protocol`
  probes; unavailable engines explicitly `BLOCKED`/`blocked_unverified` with
  reproduction steps, never mocked.
- **Phase 68 scale/concurrency** (`6e373cd`, `de6c4d6`): 1K/10K/100K cached
  keyword retrieval P50/P95 2.45/2.82, 4.19/5.23, 22.50/26.10 ms; QPS
  395.8/235.0/43.9; concurrency 1/10/50/100 zero errors/isolation failures with
  flat ~252–260 QPS (Python/GIL limitation); 1M–10M and k6/Locust HTTP load
  tests explicitly BLOCKED locally with no estimates.
- **Phase 69 reliability/deployment** (`6b8cc05`): Qdrant→lexical degraded
  recall fallback, Redis startup auto/strict behavior and mid-flight cache
  outage bypass with local BM25 version fallback, PostgreSQL auth degraded/
  fail-closed behavior, bounded span scheduler/job queue backpressure, crash/
  restart mutation-store durability and idempotent replay, corrupt backup
  restore rejection, Prometheus→OTLP/HTTP JSON metrics export with
  `prometheus_client` + dependency-free fallback, finite/zero/failure-label
  handling and secret redaction; some non-trivial mypy fixes applied in Phase
  70. 13 reliability tests passed; actionlint/zizmor/gitleaks clean; clean
  locked runtime `pip-audit` 0 unallowlisted vulnerabilities (122 deps).
- **Phase 70 clean certification** (`6965dc8` benchmark commit, `dirty=False`;
  docs/type-fix commits follow): full unit/regression suite
  `1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`; ruff clean, mypy clean (256 files), actionlint/zizmor/
  gitleaks clean; clean locked runtime pip-audit 0 vulnerabilities; fresh
  actual-dataset artifacts under `docs/benchmarks/phase62-70-certification/`,
  dashboard/gates/raw gz, refreshed README charts, fresh same-commit Track A
  BM25 baselines. Final retrieval-only results: LongMemEval-S full 500 Recall@5
  **0.9512**, Recall@20 **0.9914**, complete evidence@5 **0.9085**, complete
  session@5 **0.8915** (FAIL target), complete returned-evidence@5 **0.6191**
  (FAIL target), context **4216.6** (FAIL <=4096), P50/P95 **91.3/139.1 ms**
  (P95 FAIL <=100), ingestion **77.5 rec/s** (FAIL >=100), 0 failed; LoCoMo
  full 1,986 Recall@5 **0.6117** (multi-hop **0.3706**), Recall@20 **0.6894**,
  complete evidence@5 **0.5682**, complete session@5 **0.7998**, P50/P95
  **56.9/75.6 ms** (FAIL <=50), ingestion **243.7 rec/s** (FAIL >=250), 0
  failed; BEIR SciFact full native adapted protocol Recall@5 **0.7329**,
  nDCG@10 **0.6776**, 0 failed (optional gate PASS; beats fresh BM25 0.6645
  nDCG/0.7226 R@5, below historical dense/hybrid 0.7200/0.7199; not an official
  leaderboard submission). Strict full LME/LoCoMo gates explicitly record
  `threshold-not-met`; BEIR SciFact BM25 required gate PASS. QA/judge LLM,
  LongMemEval-M, MemoryAgentBench QA, official BEIR leaderboard/RULER,
  real competitor runs, 1M–10M, HTTP load tests, Docker/trivy/live OTLP
  collector and remote CI/CodeQL/Sonar/branch-protection remain explicit
  blockers; no unmeasured result is claimed.

## 2026-12-28 — Phases 46–60: span correctness, benchmark integrity, evidence and final certification

### Fixed / Security
- **Generation-fenced child-span indexing** (`hierarchy/span_index.py`,
  `hierarchy/span_index_state.py`): recall no longer synchronously rebuilds
  spans (bounded coalescing background sync scheduler, explicit readiness/fallback
  and configurable sync/off/wait controls); streaming parent-paginated rebuilds
  with bounded embed/write batches, durable cursor/progress, pause/resume/cancel
  and partial-failure resume; schema-v2 `index_generation` payloads,
  unpublished/published CAS generation pointers, lease renewal and pre-mutation
  validation, post-embedding parent/tombstone rechecks, generation-filtered
  search and obsolete-generation cleanup. Tests cover stale/competing workers,
  lease expiry, kill before/after upsert, concurrent hard delete, missing
  parents, pause/resume/cancel and obsolete cleanup.
- **Shared PostgreSQL span coordination** (`hierarchy/span_index_postgres.py`):
  additive lazy `span_index_coordination` table shares scope signatures, leases/
  fencing tokens, checkpoints and generation pointers across instances
  (`SPAN_INDEX_COORDINATION_BACKEND=auto|sqlite|postgres`); local disposable PG
  tests verify conflict rejection and shared visibility.
- **CodeQL #18 clear-text audit logging** (`audit/logger.py`): removed raw
  `resource_id` from plain standard logger output while preserving redacted
  structured audit events; regression tests assert secrets/API-key identifiers/
  emails are absent from plain logs.
- **Benchmark harness/gates correctness** (`bench/eval/harness.py`,
  `check_gates.py`, `gate_status.py`, workflows): shared bounded timeout pool
  (no unbounded per-call threads), explicit `shared_depth` ranking protocol
  labels, finite/completeness/identity/count/failure/token/QA-identity gate
  checks, explicit PASS/threshold-not-met/failed-quality status artifacts, and
  removal of shell `|| echo` gate swallowing while always uploading artifacts.

### Added / Changed
- **Returned-evidence multi-span packing**: query-aware bounded packing of
  non-contiguous hierarchy spans with exact-slice/gap provenance; clean full
  LongMemEval returned complete@5 improved **0.4468 → 0.6149 (+16.8 points)**,
  returned recall **0.5819 → 0.7167**, while context tokens stayed 3947.9.
- **Query planning / graph / temporal / ingestion**: possessive entity
  normalization, aggregation/facet metadata (facet expansion measured negative
  and disabled by default), optional collection weights (default equal; facts
  1.25 measured mixed), bounded graph traversal relation/confidence/valid-time/
  recorded-time/fanout/deadline filters, historical bi-temporal truth regression
  test, shared categorizer tokenization pass and batch completion JSON-reparse
  removal.
- **Observability**: bounded-label Prometheus metrics/helpers for span readiness,
  lag, outbox dead-letter, rebuild progress, sync duration, rerank skips,
  candidate counts, DB round trips, ingestion searchable delay, lifecycle
  activity and deletion verification failures; wired into retriever status/sync/
  rerank/candidate/deletion paths and monitoring guide/alerts.
- **Clean-commit actual-dataset certification** (`66fa604`, `dirty=False`;
  artifacts `docs/benchmarks/phase60-certification/`, charts
  `docs/assets/charts/`, narrative
  `docs/PHASE46_60_EVIDENCE_AND_CERTIFICATION.md`):
  LongMemEval-S full 500 Recall@5 **0.9529** / Recall@20 **0.9925** / complete
  evidence@5 **0.9085** / complete session@5 **0.8915** / returned complete@5
  **0.6149** / context **3947.9** / P50-P95 **78.1-203.8 ms** / ingestion
  **101.8 rec/s**; LoCoMo full 1,986 Recall@5 **0.6066** (multi-hop **0.3581**)
  / Recall@20 **0.6785** / complete evidence@5 **0.5631** / complete session@5
  **0.7963** / P50-P95 **47.3-61.7 ms** / ingestion **256.9 rec/s**; zero
  failed queries/samples. Fresh controlled BM25 baselines and labelled synthetic
  1K/10K scale microbenchmark included; span small-workload diagnostic exposes
  span path quality/latency regressions and remains disabled default.
- README now embeds deterministic actual-artifact SVG charts/tables, baseline
  comparison and adapter availability/reproduction matrix. Config/migrations/
  ADR 0012/progress/checklist updated. Remaining failures (LME session/returned-
  evidence/P95, LoCoMo recall/multi-hop/P95, span-enabled full certification)
  and external blockers (QA judge, LongMemEval-M/MemoryAgentBench/BEIR+
  MTEB/RULER, competitors, 100K-10M/concurrency, cloud/Sonar/remote branch
  protection) are explicit; no unmeasured results claimed.

## 2026-12-27 — Phase 38: security, scalable Qdrant span indexing, retrieval intelligence and recovery

### Fixed / Security
- **CodeQL #21/#22 bounded query parsing** (`retrieval/query_plan.py`):
  ambiguous entity/conjunction regexes replaced with linear character/word
  scanners; configurable `QUERY_MAX_CHARS`/`QUERY_MAX_TOKENS` clipping enforced
  end-to-end and at REST/MCP request boundaries; Unicode/multilingual
  preservation; adversarial length/punctuation/repetition/identifier tests and
  bounded alias resolution. Configurable `MAX_MEMORY_TEXT_CHARS` ingestion limit
  returns HTTP 400/ValidationError instead of unbounded writes.
- **Production Qdrant child-span ANN index** (`hierarchy/span_index.py`):
  tenant-filtered dedicated Qdrant span collection, deterministic point IDs,
  exact offsets/SHA-256/provenance/model/dimension/schema payloads, batch upsert,
  parent hydration, multi-span grouping/search and model/dimension mismatch
  rejection. Replaces SQLite brute-force search as the production backend;
  legacy `SpanVectorIndex` retained only as deprecated small-scale/test fallback.
- **Independent durable span-index state/outbox** (`hierarchy/span_index_state.py`):
  scoped checkpoints, model signatures, leases/fencing tokens, CAS advancement,
  retryable outbox with dead-letter visibility/retry, contiguous event sync,
  vetted fetch semantics (uncertain fetches never become deletions), fenced
  rebuilds, collection-recreation invalidation, verified deletions, hard-forget
  outbox scrubbing, cross-tenant isolation and tombstone/absent-parent
  no-resurrection reconciliation.
- **Backup/restore derived-state safety** (`deployment/metadata.py`, CLI):
  optional checksummed `lexical`/`span_state` SQLite backups; restore validates
  and then invalidates derived checkpoints, outbox rows and verification records
  so stale child spans cannot survive or resurrect; CLI passes derived paths.
- **True PostgreSQL batch mutations** (`consistency/postgres_store.py`):
  `batch_mutations_supported=True`; `begin_create_operations_batch` and
  `complete_operations_batch` execute in one transaction with sorted advisory
  memory locks, full lease/fencing/version/idempotency validation and rollback on
  mismatch. Local disposable PostgreSQL integration test added; CI confirmation
  pending.

### Added / Changed
- **Unified span-index configuration/lifecycle**: `SpanIndexSettings`/
  `build_span_vector_index` shared across SDK, REST/async service and MCP;
  explicit readiness/status helpers, startup outbox reconciliation and
  deletion-workflow verification/scrubbing.
- **Retrieval intelligence**: bounded genuine independent subquery searches,
  pronoun/entity-conditioned variants, alias-resolved second-hop retrieval,
  normalized RRF evidence fusion with provenance, entity-alias bonus,
  production evidence-aware diversity ordering, and multi-span context packing
  using authoritative child-span character ranges (`preferred_span_ranges`,
  context-assembler budget retry/provenance).
- **Actual held-out reranker calibration**: `bench/calibrate_reranker.py`
  supports local BEIR SciFact with official train fit/threshold split and
  official test held-out validation; packaged/runtime artifact replaced with
  actual-data provenance (500 docs, 45 fit / 15 threshold / 30 held-out; Brier
  0.1985, ECE 0.2548, threshold 0.65 at 1.00 selection precision / 33.3% skip).
  `RERANK_GATING` remains default false; `RERANK_PRE_CONFIDENCE_THRESHOLD`
  default is now `None` when gating is enabled.
- **Ingestion/query optimizations**: precompiled entity/fact/category/
  relationship/importance patterns; sound literal/whole-word hints for
  injection and category/topic checks; shallow categorizer copy; `MAX(rowid)`
  lexical eviction check; linear identifier scanner skipping pure-alpha prose;
  batched tombstone precheck; lighter batch identity/digests; debug-level
  missing graph relationship logs; graph/FTS/embedding hot-path reductions.
  `bench/latency_breakdown.py` added with controlled CPU/MPS/load/gating/stage
  diagnostics.
- Clean-commit actual-dataset certification (commit `9a8714c`, `dirty=False`):
  LongMemEval-S full Recall@5 0.9522 / Recall@20 0.9925 / complete evidence@5
  0.9085 / complete session@5 0.8915 / returned-evidence complete@5 0.4468 /
  context 3950 tokens / P50-P95 83.5-218.2 ms / ingestion 97.9 rec/s (102.2 on
  an intermediate identical-ingestion commit); LoCoMo full Recall@5 0.6103
  (multi-hop 0.3580) / Recall@20 0.6813 / complete evidence@5 0.5666 / P50-P95
  49.8-61.2 ms / ingestion 250.7 rec/s; zero failed queries/samples.
  Artifacts: `docs/benchmarks/phase38-certification/`, narrative
  `docs/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md`, ADR 0011,
  contextual updates in checklist/README/config/migration docs. P95, LoCoMo
  recall/multi-hop, completeness, final-run ingestion >=100 and
  span-vectors-enabled full certification remain unmet/pending and are reported
  honestly.

## 2026-12-27 — Phase 37: correctness, lexical checkpoint integrity and retrieval intelligence

### Fixed
- `bench/eval/harness.py` token-budget coverage now scores all selected documents
  at the actual cutoff (not only rank 1) and validates/trims against the exact
  serialized `"- <text>"` context; reports `context_tokens_within_budget`,
  `selected_results_cutoff` and `serialized_context_tokens`.
- Persistent lexical sync checkpoints can only advance through contiguous
  mutation events applied atomically (documents + checkpoint in one SQLite
  transaction). Removed direct write-path checkpoint advancement; fresh tenants
  initialize only when complete event history, local snapshot document IDs and
  Qdrant active counts all match (`finalize_lexical_write`). Added checkpoint CAS
  conflict handling, atomic multi-collection bootstrap replacement, monotonic
  `mark_synced`, out-of-order/gap/crash/multiprocess/restart/deletion tests.
- Prompt-injection prefilter preserves all regex/IGNORECASE and flexible Unicode
  whitespace matches, with an ASCII lowercase fast path that is semantically
  identical to the full patterns and differential/property tests.
- Batch completion semantics audited: repeated `complete_operations_batch` is
  idempotent for already-completed records while still atomically validating
  leases/fencing/versions for pending items; non-batch/PostgreSQL coordinator
  fallback compensates earlier reservations when a later reservation fails;
  `add_memories` completes succeeded Qdrant writes before raising failed items.

### Added
- Deterministic query planner (`retrieval/query_plan.py`): conjunctive/compare
  decomposition, entity/alias extraction, temporal and knowledge-update cues,
  evidence-aware diversity ordering; retriever applies selective deeper rerank
  only to genuinely multi-clause comparison queries, lexical query expansion,
  absolute-date temporal bonuses and knowledge-update recency weighting, and
  records both plan and bonus in result breakdowns.
- Independently searchable child-span vector index (`hierarchy/span_index.py`,
  opt-in `ENABLE_SPAN_VECTORS=false`): SQLite exact cosine over span offsets with
  SHA-256 verification, batch span embedding, tenant/collection scoping, parent
  candidate hydration, deletion/bootstrap/event-sync maintenance, and
  multi-span preferred excerpts with exact-source provenance (`char_ranges`,
  `multi_span_joined`). New `preload_reranker()` readiness helper.
- Lexical FTS5 ranking now fuses exact-token and Porter-stemmed BM25 strengths by
  per-document maximum (normalized) instead of additive reciprocal ranks; fixes
  common-token double counting so stemmed rare terms rank correctly.
- Ingestion write-path micro-optimizations: ASCII prompt-injection fast scan,
  precompiled semantic category/topic patterns and one shared lowercase pass;
  `lexical_docs` schema v3 adds `session_id` + index (auto-migrated) for bounded
  session-neighbour lookup. `tests/test_phase37_correctness.py` (12 tests) and
  `tests/test_phase37_retrieval_intelligence.py` (8 tests).
- Measured opt-in session-neighbour candidate expansion regressed LoCoMo
  (Recall@5 0.6076 -> 0.5991); kept off by default and documented honestly.
- Clean-commit full-dataset measurements (commit `f49dffe`, preliminary
  retrieval-only, zero failures): LongMemEval Recall@5 0.9501 /
  Recall@20 0.9904 / complete evidence@5 0.9064 /
  complete session@5 0.8894 / returned-evidence complete@5
  0.4447 / context 3947.5 tokens / P50-P95
  70.8-207.1 ms / ingestion 83.0 rec/s;
  LoCoMo Recall@5 0.6119 (multi-hop 0.3569) / Recall@20
  0.6809 / complete evidence@5 0.5682 / P50-P95
  44.5-54.6 ms / ingestion 214.6 rec/s.
  Artifacts: `docs/benchmarks/phase37-certification/` and
  `docs/PHASE37_CORRECTNESS_AND_RETRIEVAL_INTELLIGENCE.md`; unmet targets
  documented honestly.

## 2026-12-27 — Phase 36: ingestion throughput optimizations

### Added
- Atomic batch durable mutation APIs (`begin_create_operations_batch`,
  `complete_operations_batch`, coordinator `begin_create_many`/`complete_many`)
  with fencing/lease/version validation, single-transaction entity versions,
  tenant change events, atomic stale rollback and non-SQLite per-item fallback.
- `QdrantStore.count_filtered` + empty-tenant early exit in batch dedup so fresh
  tenants skip 48-query ANN duplicate searches (existing tenants keep exact
  identity suppression).
- `tests/test_phase36_ingestion_throughput.py` (4 tests), ADR 0009 and
  `docs/PHASE36_INGESTION_THROUGHPUT_OPTIMIZATION.md`.

### Changed
- `add_memories` computes one JSON snapshot per memory and reuses it for durable
  mutations, bulk upserts, lexical snapshots and trigger payloads.
- Prompt-injection prefilter avoids five regex scans on clean multi-KB texts
  while preserving every existing positive indicator pattern.
- Creation event tracking is skipped when telemetry is disabled.
- Preliminary Phase 36 full-dataset runs: LongMemEval ingestion 72.0 -> 88.1
  rec/s (target 100 still unmet), LoCoMo ingestion 156.8 -> 191.1 rec/s;
  retrieval quality stable (LongMemEval Recall@5 0.9544, P95 90.2 ms).

## 2026-12-27 — Phase 35: retrieval latency, payload hydration and tenant lexical indexing

### Fixed
- `_search_collection` now requests Qdrant vector results without payloads when
  persistent lexical snapshots are available (previous inverted flag
  transported full long-session payload text and hierarchy for every candidate).
- Lexical snapshots no longer duplicate raw `text`/derived `hierarchy`; legacy
  rows migrate via `migrate_snapshot_payloads()`/`compact()`. Externally
  recreated Qdrant collections invalidate stale derived lexical rows on the
  next write (`clear_recreated_collections`).
- Both FTS5 tables now index a deterministic `(user_id, collection)` tenant
  token and restrict queries to it before ranking; schema migrates automatically
  (`user_version=2`) with FTS rebuild.
- Batch/single writes store compact snapshots and advance the tenant lexical
  sync checkpoint, eliminating cold first-query Qdrant scroll bootstrap for
  ingested tenants.
- Final returned excerpts use stored canonical hierarchy when present, otherwise
  deterministic spans from raw text (no lazy hierarchy round trip); excerpting
  runs only on final results.
- `ENABLE_TELEMETRY` is honored by `Config`/`MemoryClient`; disabling telemetry
  skips trace creation and per-result Pydantic search-event construction.
- Reranker query text is bounded by `RERANK_MAX_QUERY_CHARS=160`; cache key
  includes the query budget.

### Changed
- Measured default tuning: `TOP_K_QDRANT=80`, balanced rerank cap 20
  (`RERANK_BALANCED_MAX_CANDIDATES`), `RERANK_MAX_PAIR_TOKENS=64`; quality-depth
  overrides remain configurable.
- `bench/eval` reports per-question retrieval profile/rerank diagnostics and
  complete latency-affecting provenance; Phase 35 preliminary full-dataset
  artifacts under `docs/benchmarks/phase35-certification/` (LongMemEval Recall@5
  0.9537, Recall@20 0.9918, P95 93.6 ms, context 3947.6 tokens; LoCoMo P95
  48.9 ms, Recall@5 0.5894 depth tradeoff).
- ADR 0008, `docs/PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md` and
  `tests/test_phase35_retrieval_hydration.py` (8 tests).

## 2026-12-27 — Phase 34: durable per-user checkpoints for global maintenance jobs

### Added
- `GlobalJobCheckpoint` (`src/hippocampai/jobs/checkpoints.py`) persists global
  maintenance job progress in the existing `lifecycle_state` store under
  namespace `job_checkpoints` (SQLite/PostgreSQL).
- Global deduplication, consolidation, TTL expiration and importance decay
  tasks commit per-user progress, skip completed users on restart, retry
  pending users after failures/hard aborts, and mark completion only after all
  users finish; accumulated counters survive restarts.
- Decay task uses coordinated `MemoryManagementService.update_memory` and
  method/property-safe protection checks; TTL cleanup keeps legacy
  `{"deleted": count}` result compatibility.
- `tests/test_phase34_job_checkpoints.py` (5 tests) and ADR 0007.

## 2026-12-27 — Phase 33: canonical hierarchy metadata and span-first retrieval

### Added
- Additive `Memory.hierarchy` / payload `hierarchy` descriptor from
  `src/hippocampai/hierarchy`: memory root, session parent link, exact
  character-offset turn/chunk spans with text SHA-256, layer/graph links and
  content-indexing policy; rebuilt on text updates without polluting user
  metadata.
- `MemoryClient.get_memory_hierarchy()` and
  `MemoryClient.backfill_hierarchy(user_id=None, dry_run=False)` for
  idempotent paginated backfill of existing payloads.
- Span-first recall excerpts validate hierarchy offsets/hashes, select the most
  query-relevant compact span, expand adjacent parent context only within the
  excerpt budget, and record selected span/root/session provenance in
  `breakdown["hierarchy_excerpt"]`; invalid/legacy payloads fall back safely.
- Full-text semantic categorization (removed 2,000-char prefix truncation).
- Budget-aware context assembly now selects compact hierarchy excerpts within
  the remaining hard token budget (labelled `excerpted` with original char
  count/offsets), supports optional timestamps/provenance/citations and explicit
  conflict-flagged annotations, and preserves hard budget enforcement.
- `tests/test_phase33_hierarchy.py`, ADR 0006 and checklist updates.

## 2026-12-27 — Phase 32: real reranker deadlines and evidence-span/token-budget accounting

### Fixed
- Reranker model loading and inference now run in a bounded worker pool with real
  request-level deadline/queue enforcement, abandonment accounting and
  backpressure; retriever falls back promptly to calibrated pre-rerank order.

### Added
- Evaluation harness separates document recall, turn evidence recall,
  returned-span evidence recall, complete returned-evidence coverage, session
  recall and QA accuracy; per-question evidence spans preserve exact character
  offsets in ingested and returned text.
- Configurable answer-context token budgets (512–8192 default) with per-budget
  evidence coverage in reports and Markdown.
- Explicit `--answer-tokenizer-model`/`ANSWER_TOKENIZER_MODEL` accounting with
  labeled engine-tokenizer and estimate fallbacks; provenance records method,
  model and estimated flag.
- `tests/test_phase32_reliability_evidence.py`, ADR 0005 and
  `docs/MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md`.

## 2026-12-27 — Phase 31 retrieval quality, token efficiency and ingestion throughput

### Fixed
- Preserved rerank tail candidates are now backfill-only and cannot outrank
  model-reranked candidates with a synthetic neutral rerank score (fixes the
  Phase 28 LongMemEval ordering regression).
- Soft session diversification applies only to explicit multi-session
  comparison queries instead of discarding distinct turns from one session;
  exact duplicate-text collapse and strict per-session overrides remain.
- Qdrant search filters are cached per tenant/scope; long-memory identifier
  extraction, categorization and graph extraction scans are bounded/optimized.

### Added
- Dual exact (`unicode61`) + Porter-stemmed FTS5 postings with rank fusion and
  self-healing migration of existing lexical databases.
- Query-aware reranking windows and bounded retrieval excerpts
  (`RETRIEVAL_EXCERPT_MAX_CHARS`, default 1,800) with ``excerpted`` /
  ``original_text_chars`` breakdown provenance.
- Hierarchical session-neighborhood score boost for adjacent turns with
  ``neighbor_boost`` provenance.
- Actual tokenizer context accounting in the evaluation harness (fallback to
  documented char estimate only for adapters without a tokenizer).
- Configurable embedding max sequence length / batch size, graph extraction
  character bound, reranker-primary default weights and opt-in rerank gating.

### Validation
- Added `tests/test_phase31_retrieval_quality.py` regressions and updated
  workflow/security tests; detailed actual-dataset measurements and remaining
  gaps are recorded in `docs/PHASE31_RETRIEVAL_QUALITY_AND_INGESTION.md`.

## 2026-12-27 — Restore scheduled/manual validation workflows (PR #99)

### Added
- `nightly-benchmarks.yml`: full actual LongMemEval-S (500), LoCoMo (1,986 QA)
  and BEIR SciFact (controlled BM25 + native HippocampAI) retrieval runs with
  pinned model/dataset revisions, checksum verification and artifact upload.
- Scheduled `qdrant-cloud.yml` strict-cloud compatibility + cleanup,
  weekly `memory-comparison.yml` research comparison, optional report-only
  `sonar_scan.yml`, and manual `large-scale.yml` for 1K–10M scale and
  concurrency 1–256.

### Changed
- CI workflow contract tests and `docs/CI.md` updated to keep scheduled jobs
  off the PR hot path.

## 2026-12-27 — Phase 28 production correctness, lexical safety and native benchmark gate

### Fixed
- Strict-mode Qdrant distributed write locks: lock collection initialization is
  idempotent and concurrency-safe, creates `holder` keyword and `beat` integer
  payload indexes, verifies existing schemas and validates server >= 1.16
  before acquisition.
- Persistent lexical synchronization no longer treats failed point fetches as
  deletions or advances checkpoints after partial/gapped mutation versions;
  non-contiguous versions fall back to bounded bootstrap.
- Scheduler/Celery lifecycle placeholders now delegate to canonical client/
  service dedup, consolidation, decay and coordinated expiration paths; global
  scans are paginated and skip pinned/protected/legal-hold/quarantined records.
- Bounded cross-encoder reranking preserves non-reranked candidate tails and
  duplicate-session provenance, preventing candidate loss when filling top-k.
- Explicit QA evaluation now fails when no answer/judge LLM is configured;
  quality gates enforce exact engine, ingest mode, dataset SHA-256, minimum
  counts, full-scope rejection and failure limits; added graded nDCG metric and
  BEIR duplicate-ID validation.
- CI benchmark gate now runs both the full actual BEIR SciFact BM25 sanity gate
  and a committed actual SciFact slice through the native HippocampAI engine,
  with separate provenance-checked gates.

### Added
- `docs/PHASE28_CORRECTNESS_AND_BENCHMARK_PLAN.md` explicit checklist/root-cause
  report and `docs/ADR/0003-lock-indexes-lexical-checkpoints-and-lifecycle-canonicalization.md`.
- Regression tests in `tests/test_phase28_correctness.py`,
  `tests/test_phaseC_lexical_persistence.py`, `tests/test_eval_*` and actual
  fixture `bench/eval/fixtures/beir_scifact_slice/`.

## 2026-12-27 — CI streamlining

### Changed
- Reduced active workflows to six: `ci.yml`, `security.yml`, `core-compose.yml`,
  `benchmark-gates.yml`, `memory-comparison.yml` (manual dispatch only) and
  `publish-pypi.yml`.
- Narrowed `core-compose` and `benchmark-gates` path triggers, added PR
  concurrency cancellation to Security/Core stack validation, removed the
  warn-only ruff-format step and replaced the extra frontend audit Docker build
  with `npm audit` on installed dependencies.

### Removed
- Report-only `sonar_scan.yml` (external Tailscale/Sonar, non-blocking),
  weekly external `qdrant-cloud.yml` (duplicated local tests and failed on
  cloud server mismatch), disabled `publish-test-pypi.yml`, and the
  memory-comparison PR trigger/profiling job (manual comparison workflow kept).
- Added `docs/CI.md` and `tests/test_ci_streamlining.py` to document and guard
  the streamlined pipeline.

## 2026-12-27 — Phase 26 industry benchmark certification, retrieval fixes and audit logging

### Added
- Actual-dataset benchmark certification framework in `bench/eval/`:
  provenance (dataset SHA-256/license/source, commit/branch/dirty, hardware,
  models/config/env, failure/raw measurements, bootstrap CIs), Recall@1/5/10/20,
  Hit/MRR/nDCG/MAP, complete evidence coverage, session recall/complete
  multi-session coverage, top-k context tokens and latency; explicit failure
  accounting; common context budget separate from cutoff candidates.
- Official LongMemEval task-aware judge/abstention prompts, LoCoMo deterministic
  category F1 scoring (`1=multi_hop, 2=temporal, 3=open_domain, 4=single_hop,
  5=adversarial`), BEIR SciFact runner, RULER loader, MemoryAgentBench metadata
  fixes; Track A controlled baselines (`bm25_sparse`, `dense_qdrant`,
  `dense_sparse_hybrid`, `raw_history`, `no_memory`), engine availability/version
  metadata, automatic adaptive retrieval profile, dashboard JSON/CSV/Markdown
  and gate CLI; k6/Locust scripts and optional suite status wrappers.
- `.github/workflows/benchmark-gates.yml` now runs the actual pinned BEIR
  SciFact controlled BM25 benchmark + quality gate (no synthetic published
  benchmark); synthetic/fixed-subset public publication jobs (`benchmark-results`
  and `comparison-results` publishers) retired.
- Committed actual-dataset evidence under
  `docs/benchmarks/phase26-certification/`: LongMemEval-S full 500 (engine +
  BM25 controlled session/turn), LoCoMo full 1,986 QA (engine + BM25), BEIR
  SciFact (BM25/dense/hybrid/native), MemoryAgentBench integration smoke,
  optional-suite BLOCKED statuses, dashboard files and narrative report.

### Fixed
- Balanced/deep retrieval now searches both typed collections when automatic
  categorization can store evidence in either collection; fast profile keeps
  single-collection routing. Full LongMemEval adapted retrieval improved to
  Recall@5 0.9273, Recall@20 0.9908, complete session coverage 0.8681@5 /
  0.9766@20.
- Recall@20 now retrieves up to the maximum cutoff (was capped at configured k);
  QA/context token budgeting stays at configured top-k.
- CodeQL alert #13: audit logger no longer writes free-form descriptions to
  standard logs; regression test asserts secrets cannot leak via logger output.
- Documentation rewritten to publish actual benchmark datasets only; synthetic
  fixtures and historical Phase A–F profiling are clearly marked internal and
  no longer linked as published benchmark claims from README/docs.

### Known unmet criteria / blockers
- Complete multi-session/evidence coverage at cutoff 5 misses 90% (passes at
  cutoff 20); strict cold-per-user LongMemEval/BEIR balanced P95 exceeds 100 ms
  (LoCoMo P95 70.9 ms passes); official end-to-end QA/abstention, MTEB,
  VectorDBBench, ANN-Benchmarks, SWE-bench Verified, RULER, k6/Locust,
  competitor native engines, 100K+ scale and token/cross-encoder/DB-call
  reduction targets remain not measured/externally blocked.

## 2026-12-26 — Phase 24 evaluation, portability rollback, observability and script hygiene

### Added
- MemoryAgentBench dataset loader (JSON/JSONL/Parquet/HuggingFace rows wrapper)
  with source filtering, deterministic context chunking, answer flattening and
  category/ID mapping; `--engine` selection with a LangGraph engine adapter.
- Non-admin tenant-scoped `GET /api/observability/overview` with runtime,
  provider/circuit, consistency and tenant memory/storage/growth metrics (no
  secrets or internal DB paths); live frontend Observability dashboard with
  loading/error/partial states and Vitest/axe tests.
- `MemoryManagementService.register_artifact_cleanup` callbacks wired in
  `async_app` to the lazily shared MemoryClient so API-service deletes clean
  graph/session/prospective/version/bi-temporal/multi-agent artifacts.

### Fixed
- Portable imports preserve IDs/metadata/confidence/timestamps when supported,
  replace/merge in place without ID loss, and restore pre-import snapshots on
  rollback (exact metadata replacement flag); real MemoryClient+Qdrant E2E
  roundtrip/rollback tests.
- `scripts/init_admin.py` no longer fails in SQLite mode when
  `POSTGRES_PASSWORD` is unset; removed stale `admin123`/hardcoded Flower
  password guidance from helper scripts and docs.
- Sanitized stale production-ready/100%/85.7% claims across primary docs with
  historical/superseded banners pointing to the gap register.

## 2026-12-26 — Phase 23 PostgreSQL stores, backups, migration and retention

### Added
- PostgreSQL-backed mutation outbox/tombstones/versions and lifecycle state
  stores selected automatically for `DB_TYPE=postgres` (psycopg2-binary added to
  SaaS dependencies/lock); SQLite remains standalone default.
- PostgreSQL metadata backup/restore via checksummed `pg_dump` custom dumps and
  guarded `pg_restore` with pre-restore safety backup.
- `hippocampai-metadata migrate-to-sqlite` dry-run/apply/overwrite migration
  with FK-ordered table copy, atomic replacement, integrity validation and
  pre-migration safety copy; Redis cache documented disposable.
- Durable `prune_consistency` maintenance job and configurable mutation/tombstone
  retention.

### Fixed
- Live PostgreSQL migration/rollback/store/backup/migration paths validated via
  integration tests and CI postgres:17-alpine service; Compose entrypoints run
  versioned migrations before serving.
- Added `docs/MIGRATIONS.md` incremental migration guide and backup/migration
  operational documentation.

## 2026-12-26 — Phase 22 final actionable gap closure

### Added
- Unified fallback telemetry: primary/fallback attempts are stitched into one
  logical invocation with shared token/cost/latency totals, fallback reasons,
  selected provider metadata and all-provider failure finalization.
- Legacy `hippocampai.api.app` compatibility lifespan initializing deployment
  validation, cache, SQLite/PostgreSQL metadata auth, rate/login limiters,
  audit logger and Socket.IO auth through shared runtime helpers.
- API key expiry bounds and rotation with optional renewed expiry; tests cover
  expired-key rejection and renewal.
- Explicit Alembic deprecation documentation pointing to
  `hippocampai-metadata`; removed the unused `ollama` SDK extra/dependency.

### Fixed
- Legacy compatibility entrypoint no longer starts with missing app-state auth
  metadata; docs now direct runtime usage to `async_app`.
- Dependency lockfile no longer installs the unused Ollama SDK (`provider_ollama`
  uses the built-in HTTP adapter).

## 2026-12-26 — Phase 21 pending gap closure

### Added
- Verifiable forgetting across nested telemetry traces/LLM invocations, Qdrant
  snapshot purge SDK/admin route, bi-temporal linked facts, remaining-memory
  provenance, audit resource content redaction, metadata backup retention CLI,
  imports with opt-in rollback, and atomic export redaction helper for
  JSON/JSONL/CSV/Parquet.
- Backward-compatible API error envelope with `request_id`, offset pagination
  across memory/session/jobs/monitoring/consistency/consolidation/compaction/
  dashboard endpoints, bounded cross-collection retrieval concurrency
  (`RETRIEVAL_SEARCH_WORKERS`), and tenant ownership checks on legacy
  healing/prediction/collaboration routes.
- Frontend ESLint/Vitest/Testing Library/axe accessibility tests, Playwright
  Chromium login-flow E2E smoke tests, accessible layout controls/labels, and
  blocking CI frontend lint/unit/accessibility/E2E gates.

### Fixed
- Corrected read-only POST scope handling for `/v1/healing/full-check`,
  standardized Parquet import without pandas, and preserved direct-call
  defaults for paginated route helpers.

## 2026-12-26 — Phase 20 security review remediation

### Fixed
- Enforced tenant ownership on lifecycle temperature/migration/stats and
  monitoring endpoints; Socket.IO space/agent membership checks + API-key
  revalidation and admin revoke/rotate/delete connection disconnection.
- Mounted `/auth` routes with public-only validate/signup, disabled anonymous
  signup under authentication, required matching API keys for session
  validation, removed frontend placeholder tokens and fixed credential storage.
- Hardened compose defaults, required secrets, loopback binds, internal service
  ports and Redis authentication in main/core compose; replaced frontend dev
  server with non-root production nginx bundle; removed tracked DuckDB files.
- Made mypy, pip-audit and Trivy blocking with narrow unfixed-advisory
  allowlists; reconciled Gitleaks test false positives; upgraded secure
  Python 3.11+ dependency baseline (sentence-transformers 5.7,
  transformers 5.27, filelock/dnspython fixes, Pillow removed).
- Added per-tenant bounded BM25 cache, paginated rebuilds, bounded reranking,
  independent graph hydration, monotonic BM25 write versions and async recall
  offload; embedding migration now uses shadow collections with cutover and
  rollback; procedural trust gates/quarantine; explicit OTLP/Langfuse exporters.

## 2026-12-26

### Added
- Phase 19 final hardening: remote MCP `streamable-http`/`sse` transports with
  bearer-token auth (`MCP_AUTH_TOKEN`), `--read-only`/`MCP_ALLOWED_TOOLS` scopes;
  durable job history pruning (`prune_jobs`, `JOBS_RETENTION_DAYS`); request-ID
  correlation in redacted audit metadata; retention utility/novelty preservation
  thresholds; memory quarantine/release trust controls and lifecycle routes;
  admin capability matrix (`GET /api/diagnostics/capabilities`); retrieval
  per-session/per-type diversity caps.
- Phase 18 operations console (`/operations`) for background jobs, dead-letter
  triage/requeue, consistency status and reconciliation with optional orphan purge.
- Phase 17 provider streaming (`BaseLLM.stream_chat` for OpenAI/Groq/Anthropic/
  Ollama) and explicit `FallbackLLM` chains (`LLM_FALLBACK_PROVIDER/MODEL`).
- Phase 15 per-adapter circuit breakers (`LLM_CIRCUIT_BREAKER_*`) and
  `circuit_open` telemetry classification.
- Phase 14 scheduled lease-fenced `reconcile_mutations` / `retention_policies`
  maintenance jobs; Phase 13 API lifecycle state wiring + `/api/lifecycle/*`
  feedback/TMS/retention routes; Phase 12 request body limits, login/session
  validation throttling, log/audit redaction and distributed default-password
  rejection.
- Phase 11 lease-fenced background worker with heartbeats, fencing tokens,
  graceful lease release, concurrency backpressure and dead-letter admin routes;
  Phase 10 bounded local TTL/LRU cache + durable job leases; Phase 8 durable
  mutation outbox/tombstones/versions/idempotency; Phase 9 durable lifecycle
  state; Phase 7 provider presets/API parity/webhook SSRF guards; Phase 5–6
  forgetting/TMS/retention/consolidation/context/feedback hardening; Phase 3–4
  SQLite standalone runtime, deployment profiles, migrations, backup/restore.

### Fixed
- Stacked branch merge conflicts resolved; duplicate middleware deduplicated and
  final engineering tracker/gap register reconciled with `main`.

## Earlier development
- Initial memory engine, hybrid retrieval (vector + BM25 + RRF + reranker),
  knowledge graph, sessions, bi-temporal facts, procedural/prospective memory,
  consolidation/sleep-phase pipelines, telemetry/tracing, MCP stdio server,
  REST API and React frontend.
