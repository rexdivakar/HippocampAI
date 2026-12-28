# Phases 46–60 — span correctness, evidence retrieval, benchmark integrity and final certification

Base: `main` at `660d48464a99c42eb5fbe3e26fcceee916039fdd` (Phase 38 merged, PR #107).
Stacked PR branches:
- `phase46-48-span-retrieval-correctness` (`93242ad`) — engine correctness, span
  generations/PG coordination, evidence excerpts, graph/temporal, observability,
  ingestion micro-optimizations.
- `phase58-60-benchmark-certification` (`66fa604` harness/gates + certification
  artifacts/docs commit) — benchmark harness timeout isolation, strict
  gates/protocol integrity, clean-commit certification, README charts/tables,
  docs/checklist/changelog.

This report records what was implemented, measured and validated, including
negative experiments, unmet targets and external blockers. No unmeasured suite
is labelled passed. Machine-readable evidence is under
[`docs/benchmarks/phase60-certification/`](../../benchmarks/phase60-certification/README.md);
charts under [`docs/assets/charts/`](../../assets/charts).

## 1. Baseline independently verified

- Clean `main` `660d484`: full suite reproduced **1427 passed, 30 skipped,
  0 failed** with fresh isolated Qdrant/Redis/SQLite paths.
- Phase 38 full actual-dataset metrics were **not** treated as current: a fresh
  clean-commit rerun at `66fa604` was executed and is used in README/charts.
- Local disposable services only (Qdrant `127.0.0.1:6333`, Redis `6399`,
  PostgreSQL `55432` under the session temp dir); no production data/collections
  touched; no secrets committed; historical Phase 26–38 artifacts preserved.

## 2. Phase 46 — critical span-index correctness and recovery

### 46.1 Nonblocking recall + bounded background sync

Root cause: `HybridRetriever.retrieve()` synchronously called
`sync_tenant()`, which could enter a full scoped rebuild during recall.

Implemented:
- `QdrantSpanVectorIndex.request_sync()` backed by a bounded coalescing daemon
  scheduler (`_SpanSyncScheduler`): max queue size, per-scope coalescing,
  write-version priority, bounded batches per slice, cooperative step budget,
  requeue while behind, explicit dropped/coalesced/failed/requeued stats.
- `SPAN_INDEX_SYNC_MODE=background` default; explicit `sync` (compatibility/tests)
  and `off`, optional `SPAN_INDEX_SYNC_WAIT_TIMEOUT_MS` read-after-write hook.
- `HybridRetriever._sync_persistent_spans()` schedules work in background mode and
  never triggers synchronous full rebuild; parent retrieval remains the
  deterministic fallback while derived scopes are unready. `span_index_status()`
  / `indexing_status()` expose readiness, lag, pending/failed/dead-letter, sync
  queue/running and rebuild job/cursor/progress.
- Per-tenant limits via bounded queue + coalescing, scoped state, shutdown on
  close. Config/contract parity across SDK/async REST/service/MCP.

Tests: `tests/test_phase46_span_correctness.py` (background nonblocking,
coalescing, readiness, retriever path, streaming rebuild/pause/resume/cancel,
stale worker/competing worker, kill before/after upsert before checkpoint,
concurrent hard delete/tombstone, missing parent, etc.) — 8 passed.

### 46.2 Streaming rebuild

Root cause: `rebuild_scope()` collected whole scope documents + all span pieces
in memory and embedded them in one call.

Implemented server-side parent Qdrant offset pagination (legacy custom scroll
callbacks sliced for compatibility), bounded span/character embedding/write
batches (`SPAN_INDEX_REBUILD_PAGE_SIZE`, `SPAN_INDEX_EMBED_BATCH_SPANS`,
`SPAN_INDEX_EMBED_BATCH_CHARS`), durable `span_rebuild_jobs` row with cursor,
processed/total counters and status; cooperative pause/cancel; failed job
retains cursor for idempotent resume; page-budget slice returns incomplete
state and resumes on next background task; query/UI-observable progress.

### 46.3 Generation-aware fencing

Root cause: delete-then-upsert replacement had no published generation boundary;
a stale worker could write/publish over newer points after lease expiry.

Implemented:
- Child-span schema v2 payload + payload index `index_generation`, monotonic
  per-scope generation counter, unpublished-build vs `published_generation` CAS
  pointer, retrieval filters by published generation.
- Lease renewal during batches/pages, `validate_scope_lease` before **every**
  external Qdrant delete/upsert and before CAS checkpoint/publication; parent/
  tombstone liveness re-verified after embedding before writes; obsolete
  previous generation cleaned after publication; cancelled generation cleaned.
- Stale/competing workers cannot publish (fencing/CAS failure); old published
  generation stays visible during failures/cancel/pause; deterministic IDs make
  resuming the same generation idempotent.

### 46.4 Distributed PostgreSQL coordination

Root cause: SQLite span state was instance-local in distributed deployments.

Implemented `PostgresSpanCoordination` + `CoordinatedSpanIndexStateStore`
(`src/hippocampai/hierarchy/span_index_postgres.py`): shared PostgreSQL table
`span_index_coordination` stores scope signatures, leases/fencing tokens,
checkpoints and generation counter/published pointer with transactional
row/advisory locking; lazy additive table creation; `auto` selects postgres when
`DB_TYPE=postgres` else sqlite; explicit override. SQLite remains standalone
store/local outbox/job cache. Tests with local disposable PG verify two
instances cannot acquire conflicting leases or publish conflicting generations,
and instance B sees A's published generation over shared Qdrant.

## 3. Phase 47 — evidence, hierarchy and ablations

### Returned-evidence excerpt packing (47.2)

Root cause: `select_hierarchy_excerpt()` expanded only contiguous adjacent
siblings, omitting non-adjacent evidence turns in long session memories.

Implemented query-aware bounded packing of multiple non-contiguous positive-
overlap spans within the same character budget, keeping exact source slices
intact with `\n...\n` gaps only between non-adjacent spans, deterministic
ordering, max span cap (default 8), prefix/morphology token matching with capped
query terms, and provenance (`char_ranges`, `multi_span_joined`, selected IDs,
`span_count`, contiguous `char_start`/`char_end` only when contiguous).
Preferred-span-vector paths retained. 15 new tests cover budget, exact-source
substring matching, Unicode/overlap/small-residual budgets and deterministic
fallback.

Result: clean LongMemEval-S returned-evidence complete@5 **0.4468 → 0.6149
(+16.8 pts)** and returned-span recall **0.5819 → 0.7167 (+13.5 pts)** with
context tokens slightly lower (3947.9) and P95 218.2 → 203.8 ms. Target 0.90
still **FAIL**; no metric redefinition.

### Span-enabled ablation (47.1)

10-sample LongMemEval diagnostic (same clean commit, forced synchronous span
mode; not full certification) saved under
`docs/benchmarks/phase60-certification/span_ablation/`:

| Mode | R@5 | Returned complete@5 | Context tokens | P50/P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| disabled | 1.000 | 0.800 | 3698.3 | 66.5 / 177.8 | 104.7 |
| enabled Qdrant | 1.000 | 0.200 | 951.7 | 6202 / 6603 | 12.6 |
| enabled SQLite legacy | 1.000 | 0.200 | 951.7 | 80.7 / 1587.7 | 15.9 |

The span path currently returns only tiny preferred-span excerpts (lost
returned evidence) and has severe per-memory Qdrant write/search + sync rebuild
cost on this workload. It is **not** production-ready by default; span vectors
remain opt-in/disabled default, and full span-enabled certification is pending
(note: this diagnostic only confirms plumbing works end-to-end). Next work:
batch child-span delete/upsert/verify per batch, avoid sync rebuild on first
recall, increase preferred-span excerpt context coverage, then run matched
full-dataset ablations.

### Long-document / hierarchy limitations (47.3)

Full raw/lexical text, hierarchy spans and graph bounds remain preserved; no
information was dropped to improve throughput. Summary multi-vector/late
chunking and long-document boundary position audits are **NOT STARTED** beyond
existing span-first excerpts; category 47.3 remains partial.

## 4. Phase 48 — multi-hop, graph, temporal intelligence

### Query planning and LoCoMo quality (48.1/48.4)

Root cause analysis using Phase 38 raw result + dataset/lexical DB:
- Phase 31→35 default depth changes (`TOP_K_QDRANT 200→80`,
  `RERANK_BALANCED_MAX_CANDIDATES 60→20`, `RERANK_MAX_PAIR_TOKENS 128→64`) caused
  most LoCoMo Recall@5 regression (0.6858 → 0.5895); Phase 37 lexical BM25 max-
  strength fusion recovered to ~0.612. Restoring old depth still only reaches
  ~0.686/0.402 (multi-hop) — below 0.75/0.50; candidate generation/embedding/
  reranker gaps dominate.
- Failure taxonomy (Phase 38): 0 evidence not indexed, 0 context omission;
  candidate-set misses dominate (39.4% evidence outside top20; multi-hop 56.4%
  outside top20, open-domain 71.1%). Planner only triggered `multi_hop` on
  14/282 LoCoMo multi-hop queries; possessive entities (`Caroline's`) were not
  normalized.

Implemented and tested:
- Possessive entity normalization (`Caroline's → Caroline`, plural possessive).
- Aggregation/facet query metadata (plural/aggregation cues + bounded focus
  variants), recorded in `QueryPlan.summary()`; retrieval facet expansion remains
  opt-in (`enable_facet_expansion=False` default).
- Optional cross-collection score weights (`RETRIEVAL_FACTS_WEIGHT`,
  `RETRIEVAL_PREFS_WEIGHT`, default equal 1.0), wired through config/contracts/
  retriever/service.
- Negative experiments honestly disabled:
  - Full LoCoMo with facet expansion enabled: Recall@5 **0.6055** (-0.48pt vs
    0.6103), P95 **131.4 ms** (+70 ms). Not enabled.
  - Full LoCoMo with facts collection weight 1.25: Recall@5 **0.6112** (+0.09pt),
    multi-hop **0.352** (-0.6pt), P95 64.3 ms (+3 ms). Default equal weights kept.
- Clean full LoCoMo run: Recall@5 **0.6066**, multi-hop **0.3581**, Recall@20
  **0.6785**, complete evidence@5 **0.5631**, complete session@5 **0.7963**,
  P50/P95 **47.3/61.7 ms**, ingestion **256.9 rec/s**, 0 failures. Targets
  0.75/0.50/50 ms remain **FAIL**; honest negative result recorded. Full LME
  Recall@5 **0.9529** / Recall@20 **0.9925** / evidence@5 **0.9085** pass;
  session@5 0.8915 and returned evidence 0.6149 still fail.

### Bounded graph traversal and temporal memory (48.2/48.3)

Implemented optional `GraphRetriever.search()` filters: relation-type filter,
minimum edge confidence, `as_of` valid-time and recorded-time filtering,
per-node fanout cap, absolute deadline composing with internal time budget,
tenant/node-type isolation, bounded BFS with best-depth/weight cycle suppression
and telemetry (`filtered_edges`, `filtered_nodes`, `deadline_exhausted`).
Added historical truth-preservation test for bi-temporal revision (original
valid_to closed at new effective time rather than record time; both versions
queryable via history; new value valid after change). Tests
`tests/test_phase48_graph_temporal.py` pass. Full adversarial graph/temporal
benchmark remains pending; existing bi-temporal/temporal suites retained.

## 5. Phase 49/50 — latency, ingestion and resource efficiency

- Full-workload LME P95 improved 218.2 → **203.8 ms** (still FAIL ≤100 ms), P50
  83.5 → 78.1 ms. LoCoMo P50 improved 49.8 → 47.3 ms, P95 61.2 → 61.7 ms (FAIL
  ≤50). No new full-workload stage profile was completed; controlled Phase 38
  MPS/CPU/gating diagnostics remain the stage-level reference. No unsupported
  latency claim is made.
- Ingestion: shared single tokenization pass between semantic category/tag
  assignment; avoided redundant JSON round-trip of batch result object in fast
  batch completion. Clean full LongMemEval reached **101.8 rec/s** (first clean
  stable ≥100; up from 97.9 final/102.2 intermediate) and LoCoMo **256.9 rec/s**
  (target ≥250). Records accepted vs durably stored vs searchable are not yet
  instrumented separately in the harness beyond the synchronous write path;
  async durable ingestion/backpressure/tenant quotas/DLQ remain **PENDING**
  (existing job queue/checkpoints retained). Full instrumentation of DB calls
  per record not completed.
- Adaptive reranker calibration/backends: actual-data SciFact calibration
  artifact retained (Phase 38; modest Brier 0.1985 / ECE 0.2548); no new
  held-out cap sweep/Brier calibration beyond the controlled Phase 38
  diagnostic; ONNX/CoreML/OpenVINO remain blocked/non-dominant on Apple arm64.

## 6. Phase 51–55 — lifecycle, QA, industry benchmarks, competitors, scale

- **Lifecycle (51):** existing retention/TMS/consolidation/forgetting suites
  retained; no new multi-week simulated lifecycle quality evaluation completed.
  Status **PENDING** (not claimed).
- **End-to-end QA (52):** **BLOCKED**. No answer/judge LLM credentials/provider
  configured; local cached Qwen GGUF has no llama-cpp runtime installed and is
  not an official judge. Retrieval-only results are explicitly not answer
  accuracy. Exact prerequisites: configure OpenAI/Anthropic/Groq credentials or
  install a local OpenAI-compatible/Ollama-compatible model server, then run
  `bench/eval/run_eval.py` without `--no-qa` with pinned answer/judge models,
  fixed prompts/token budgets (512–8192). Official QA/abstention metrics are
  null and not fabricated.
- **Industry benchmarks (53):** LongMemEval-S full and LoCoMo full run on actual
  local datasets; BEIR SciFact slice gate run/passes locally. LongMemEval-M not
  downloaded; MemoryAgentBench full competency QA blocked without judge (loader
  smoke retained); NFCorpus/FiQA/MTEB/RULER absent; SWE-bench Verified not run
  as not a direct memory benchmark. **PARTIAL/BLOCKED** with exact privileges/
  datasets needed.
- **Competitors (54):** adapters exist for Mem0 OSS (`bench/eval/engines/mem0.py`),
  Zep Cloud (`zep.py`), LangGraph Store (`langgraph.py`) and historical Graphiti
  comparison script; packages (`mem0ai`, `zep-cloud`, `langgraph-checkpoint`,
  `graphiti-core`) are not installed and hosted engines require unavailable
  credentials/services. Letta, MemOS, Cognee, Supermemory have no verified
  adapter; none labelled implemented. **BLOCKED** — do not claim matched
  competitor results.
- **Scale (55):** only labelled **synthetic** local microbenchmark executed
  (`bench/scalable_retrieval.py`): 8 tenants ×125 = 1K docs cached query P95
  2.09 ms / 518 qps, first-build P95 3.87 ms; 8×1250 = 10K docs cached P95 3.71
  ms / 297 qps, first-build P95 18.19 ms, zero tenant-scope leaks/scans after
  cache warm. This is not actual-dataset certification. 100K/1M/10M and
  concurrency 128/256 were **BLOCKED** by local time/capacity; manual scale
  workflow remains available.

## 7. Phase 56 — reliability and security

Implemented/validated locally:
- CodeQL alert #18 (`py/clear-text-logging-sensitive-data`): removed raw
  `resource_id` from standard audit logs; audit event store retains redacted
  structured records. Tests assert API key IDs/names/emails/passwords/secrets do
  not appear in plain logs (`tests/test_phase47_audit_logging.py`, 3 tests).
- Span-index fault/recovery tests: lease expiry during embedding/competing
  rebuild, kill between delete/upsert, kill after upsert before checkpoint
  commit, concurrent hard delete, tombstone/absent parent no-resurrection,
  stale outbox completion scrubbing, model/dimension/schema mismatch,
  cross-tenant isolation, restart/outbox reconciliation, restore invalidation.
- PostgreSQL shared coordination local disposable integration passes; PG batch
  atomic transaction test passes (`tests/test_phase38_postgres_batch.py`).
- Existing service outage/Redis fallback/lock contention/forgetting/security
  suites retained and full suite passes (below). Large-scale chaos/network/disk
  fault certification not run; **PARTIAL** honest.

## 8. Phase 57 — observability and diagnostics

Added bounded-label Prometheus metrics/helpers in
`src/hippocampai/monitoring/prometheus_metrics.py` for span index readiness,
checkpoint lag, outbox pending/failed (dead-letter), rebuild progress, sync
duration, rerank skipped reasons, retrieval candidates, DB round trips,
ingestion searchable delay, lifecycle activity and deletion verification
failures. Helpers sanitize/hash scope labels (never raw user IDs/memory text/
secrets), tolerate missing/invalid fields and no-op if prometheus-client is
absent. Wired into `HybridRetriever.span_index_status()`,
`reconcile_span_index()`, span sync path, rerank skip/candidate observations and
deletion verification; monitoring guide updated with PromQL/alert rules.
Tests: `tests/test_phase47_observability_metrics.py` (7 passed). Existing
structured logging/redaction/telemetry retained. Dashboard/alerting deployment
validation is pending external monitoring stack.

## 9. Phase 58 — benchmark harness/gates/CI correctness

- Shared bounded timeout worker pool replacing per-call executors in
  `bench/eval/harness.py` with stats/provenance (`timeout_executor`); no
  unbounded thread leak on hanging queries; queued overflow explicit; tests
  cover reused workers, abandoned tracking and subsequent calls.
- Explicit `shared_depth` ranking protocol labels in harness report/provenance,
  dashboard and CSV/Markdown (`requested_k`, `cutoffs`, `independent_k_requests=false`).
- Stricter gate checks in `bench/eval/check_gates.py`: finite metrics
  (NaN/Inf rejection), artifact completeness/results length, exact dataset/
  sample/question identity/checksum, engine/fairness/ingest mode, valid commit
  SHA, failure-accounting cross-checks, ranking protocol, QA answer-model
  identity, actual token-budget coverage; `allow_nan=False` output.
- `quality_gates.json` LongMemEval targets updated to current acceptance
  thresholds; existing controlled BM25/slice gates retained. Local native BEIR
  SciFact slice gate ran against the final commit **PASS** (Recall@5 0.75,
  nDCG@10 0.6577); LME full gate correctly reports explicit
  **threshold-not-met** (session@5, returned-evidence@5 failures; gate status
  artifacts included).
- `nightly-benchmarks.yml` / `benchmark-gates.yml` no longer swallow gate
  failures with `|| echo`; each captures exit code, writes explicit
  `gate_status.json` + step summary (`PASS`/`threshold-not-met`/`failed-quality`),
  always uploads artifacts and exits non-zero on failure. `actionlint` and YAML
  parse pass. Remote CI/CodeQL/Sonar scheduled runs **PARTIAL/BLOCKED** (not
  claimed green); branch protection on `main` currently has no required status
  checks/reviews (reported honestly; no self-bypass).

## 10. Phase 59–60 — final certification, comparison and cleanup

### Clean-commit actual-dataset metrics (`66fa604`, `dirty=False`)

| Metric | Phase 38 (`9a8714c`) | Phase 60 (`66fa604`) | Target / status |
| --- | ---: | ---: | --- |
| LongMemEval-S Recall@5 | 0.9522 | **0.9529** | ≥0.95 PASS |
| LongMemEval-S Recall@20 | 0.9925 | **0.9925** | ≥0.99 PASS |
| LongMemEval complete evidence@5 | 0.9085 | **0.9085** | ≥0.90 PASS |
| LongMemEval complete session@5 | 0.8915 | **0.8915** | ≥0.92 FAIL |
| LongMemEval complete returned-evidence@5 | 0.4468 | **0.6149** | ≥0.90 FAIL (+16.8pt) |
| LongMemEval mean context tokens | 3949.9 | **3947.9** | ≤4096 PASS |
| LongMemEval P50/P95 ms | 83.5/218.2 | **78.1/203.8** | ≤100 FAIL |
| LongMemEval ingestion rec/s | 97.9 | **101.8** | ≥100 PASS |
| LoCoMo Recall@5 | 0.6103 | **0.6066** | ≥0.75 FAIL |
| LoCoMo multi-hop Recall@5 | 0.3580 | **0.3581** | ≥0.50 FAIL |
| LoCoMo Recall@20 | 0.6813 | **0.6785** | — |
| LoCoMo complete evidence@5 | 0.5666 | **0.5631** | — |
| LoCoMo complete session@5 | 0.7957 | **0.7963** | — |
| LoCoMo P50/P95 ms | 49.8/61.2 | **47.3/61.7** | ≤50 FAIL |
| LoCoMo ingestion rec/s | 250.7 | **256.9** | ≥250 PASS |
| Failed queries / samples | 0/0 | **0/0** | PASS |

### Controlled baseline comparison (fresh same commit, Track A vs Track B)

| Dataset | Engine/Track | Recall@5 | Recall@20 | P95 ms | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| LongMemEval session | HippocampAI Track B | **0.9529** | **0.9925** | 203.8 | full engine; higher recall |
| LongMemEval session | BM25 sparse Track A | 0.9180 | 0.9809 | 9.1 | in-memory sparse; much faster |
| LoCoMo turn | HippocampAI Track B | **0.6066** | **0.6785** | 61.7 | full engine; higher recall |
| LoCoMo turn | BM25 available-text Track A | 0.4853 | 0.6358 | 5.2 | in-memory sparse; much faster |

BEIR SciFact historical controls (Phase 26 actual full artifacts): native
HippocampAI nDCG@10 0.6458 vs BM25 0.6645 / dense 0.7200 / hybrid 0.7199 —
native loses there honestly. HippocampAI's worth shown by measured evidence:
higher actual-dataset recall/evidence quality, richer memory lifecycle/
metadata/security/multi-tenant correctness features; Pareto tradeoff vs sparse
BM25 is slower latency/throughput. Real commercial competitor comparisons remain
blocked (no fabricated wins).

### README/charts and cleanup

- README embeds deterministic SVGs generated from actual artifacts
  (`bench/generate_readme_charts.py`): LongMemEval targets, LoCoMo targets,
  ingestion/P95 performance, recall-vs-latency Pareto, baseline comparison;
  machine-readable tables, PASS/FAIL labels, adapter availability/commands and
  blocker list. Charts honestly mark unmet targets red and note non-comparable
  tracks/protocols.
- Added full Phase 60 certification directory (raw `.json.gz`, summary CSVs,
  condensed metrics JSON, Markdown, gate statuses, baselines, span ablation,
  synthetic scale microbenchmark) and updated README/docs/benchmarks/checklist/
  changelog/config/migration/ADR.
- Removed no historical evidence; local disposable services stopped after
  validation; only temp disposable data cleaned; repository contains no secrets
  or untracked benchmark junk.

## Validation summary

- **Final combined stack full local suite:** **1482 passed, 24 skipped, 0 failed**
  (fresh isolated Qdrant/Redis/SQLite/jobs/lexical paths; disposable local PG
  with optional PG tests enabled; 1506 collected). Baseline `660d484`:
  1427 passed, 30 skipped.
- `ruff check .` clean; `mypy src --ignore-missing-imports` clean (256 files);
  `actionlint .github/workflows/*.yml` clean.
- Target-specific tests: `tests/test_phase46_span_correctness.py`,
  `test_phase46_postgres_coordination.py`, `test_phase47_evidence_excerpt.py`,
  `test_phase47_audit_logging.py`, `test_phase47_observability_metrics.py`,
  `test_phase48_graph_temporal.py`, `test_phase48_query_planning_quality.py`,
  updated/new `test_eval_protocol.py`, `test_eval_gates.py`,
  `test_eval_dashboard.py` all pass.
- Fresh controlled baselines and native BEIR slice gate validated on clean
  commit; local disposable PostgreSQL batch + coordination tests pass.
- Remote GitHub Actions/CodeQL re-scan/SonarQube/cloud/scheduled runs are
  pending after PR push; not claimed green. Branch protection currently has no
  required checks/reviews.

## Remaining tasks / external blockers (exact prerequisites)

1. **Span-enabled full certification / span path efficiency:** full matched
   LME/LoCoMo runs for disabled vs Qdrant enabled vs SQLite reference were not
   completed; small diagnostic showed returned-excerpt truncation and large
   latency/ingestion regression. Next: batch child-span writes/deletes/counts per
   batch in `QdrantSpanVectorIndex`, avoid synchronous first-recall rebuild, improve
   preferred-span context coverage; then run matched full runs with unique
   collections and record artifacts. No credentials needed, just time and the
   local Qdrant service.
2. **LoCoMo quality (75%/50%):** requires substantially better candidate
   generation/embedding/reranker quality than default bge-small + MiniLM-L6;
   current depth restoration still ~0.686/0.402. Exact next: evaluate stronger
   local reranker/embedding or multi-vector/hierarchical child indexing under
   matched Track B budgets, not tuning on held-out labels; current negative facet/
   weight defaults stay off.
3. **LME tail latency/complete-session/returned-evidence:** P95 203.8 ms and
   session@5 0.8915/returned-evidence 0.6149 remain below targets. Next: full
   production-scale stage profiling (graph/lexical/heap/rerank queue) and
   evidence-complete context packing within 4096 tokens.
4. **QA/answer judge (52):** blocked on configured answer/judge LLM credentials
   or local OpenAI-compatible server; exact command:
   `python -m bench.eval.run_eval --dataset locomo --path <dataset> --engine hippocampai` (no `--no-qa`)
   with pinned `--answer-model`, judge provider credentials, token budgets
   512–8192. Official QA numbers currently null, never fabricated.
5. **LongMemEval-M / MemoryAgentBench / NFCorpus / FiQA / MTEB / RULER /
   SWE-bench / ANN-Benchmarks / VectorDBBench / k6 / Locust:** missing pinned
   datasets/packages/credentials/dedicated hardware; local `mteb`, `beir`,
   `llama_cpp`, competitor packages not installed. Install/download from
   official sources with licenses/checksums and run manual workflows; no
   synthetic substitute claimed.
6. **Competitors (54):** install isolated `mem0ai`, `zep-cloud`,
   `langgraph-checkpoint`, `graphiti-core` + Neo4j and required model keys (or
   implement/verify Letta/MemOS/Cognee/Supermemory adapters); no hosted
   credentials available. No competitor scores claimed.
7. **Scale/concurrency (55):** 100K/1M/10M and concurrency 128/256 need dedicated
   remote/manual workflow capacity; local synthetic 1K/10K microbenchmark only.
8. **CI/branch protection/remote review findings:** push branches/open PRs for
   remote checks; configure required status checks/reviews in GitHub branch
   protection (currently none); rerun CodeQL to confirm #18 closed and triage any
   new automated findings; SonarQube/cloud workflows require secrets.
