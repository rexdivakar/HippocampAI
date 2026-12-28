# Phase 38 — security, scalable child-span indexing, recovery and retrieval certification

Base: `main` at `f865da4d75a89b07bff7c3c99ad467efbc00d5f6` (PR #106 merged).
Branch: `phase38-security-scalable-spans`. This phase prioritizes P0 security and
correctness/recovery before retrieval intelligence, ingestion/query performance
and honest actual-dataset certification. Official QA/judge scoring, competitor
runs, large-scale (100K–10M), full BEIR, ONNX/CoreML/OpenVINO and cloud/Sonar
scheduled runs remain externally blocked as listed below.

## P0 — query planner security (CodeQL #21/#22)

`src/hippocampai/retrieval/query_plan.py` previously used two ambiguous regular
expressions: a nested-quantifier capitalized-entity matcher and a clause splitter
mixing unbounded `\s*`/`\s+` alternatives. Both are replaced with explicit bounded
character/word scanners:

- query input is clipped by configurable character and whitespace-token limits
  (`QUERY_MAX_CHARS` default 4096/hard ceiling 32768, `QUERY_MAX_TOKENS` default
  512/hard ceiling 2048); the clip is linear and preserves Unicode text;
- entity phrase extraction, clause connector splitting (`;`, `and then`,
  `as well as`, `while`, `whereas`, `, and`) and simple `and` question splits use
  bounded linear token scans with no backtracking regexes;
- alias resolution, temporal-term extraction and evidence-aware diversity are
  bounded; candidate evidence text is clipped (4096 chars, 512 candidates);
- the retriever uses the clipped query end-to-end for routing, embedding,
  lexical search, reranking and scoring.

Security/regression tests (`tests/test_phase38_security_correctness.py`) cover
extremely long queries (200K chars), Unicode/whitespace, repetitive connectors,
nested punctuation, malformed identifiers, token/character clipping and bounded
alias resolution; they also assert the former ambiguous regex names are absent.

## P0 — production Qdrant child-span ANN index + durable recovery

Phase 37 only had an opt-in SQLite exact-cosine span index that loaded every
tenant embedding into Python (`fetchall`). Phase 38 adds:

- `QdrantSpanVectorIndex` (`src/hippocampai/hierarchy/span_index.py`):
  dedicated tenant-filtered Qdrant collection `*_span_vectors` (configurable via
  `SPAN_VECTOR_COLLECTION`), no duplicated raw span text, payload fields for
  `user_id`, `collection`, `memory_id`, `span_id`, offsets, exact-slice SHA-256,
  provenance, schema/model/dimension version; deterministic UUIDv5 point IDs;
  batch upsert, exact-range/span-ID search, parent hydration, multi-span parent
  grouping, delete/collection/user removal verification. ANN search uses Qdrant
  filter conditions (`user_id` + `collection` + `model_id` + `dimension` +
  schema version) and bounded `hnsw_ef`.
- `SpanIndexStateStore` (`src/hippocampai/hierarchy/span_index_state.py`):
  independent SQLite durable state/outbox for derived span indexing with
  per-`(user_id, collection, backend)` scoped checkpoints, model/dimension/span
  collection signatures, leased sync workers with monotonically increasing
  fencing tokens and CAS checkpoint advancement, retryable outbox intents
  (attempt limits, dead-letter visibility, operator `retry_outbox`), superseded
  intent cancellation, and verified deletion records.
- Contiguous change-log synchronization: `sync_scope`/`sync_tenant` only advance
  a span checkpoint after contiguous mutation events are fetched and applied;
  uncertain fetches never become deletions or checkpoint advances; version gaps
  trigger a full scoped rebuild. Writes enqueue durable intent before embedding/
  Qdrant writes and complete only after Qdrant count verification. Rebuilds use
  fenced leases, rebuilding only one scope at a time. Qdrant span collection
  recreation invalidates all scope checkpoints so stale checkpoints cannot skip
  events.
- Deletion/hard-forget guarantees: span deletion removes all child spans for the
  memory across model versions and records verification (`spans_deleted`,
  `parent_inactive`, `verified`); reconciliation refuses to recreate spans for
  absent/inactive/tombstoned parents and deletes any stale write if its outbox
  row was scrubbed concurrently. Hard forget removes all outbox rows for the
  memory; `delete_user` removes tenant state/outbox/verifications while leaving
  other tenants untouched. Model/dimension changes purge stale scope vectors and
  reject stale searches; an existing incompatible span collection schema fails
  loudly instead of silently mixing dimensions.
- Lifecycle/config parity: `SpanIndexSettings`/`EngineSettings` and
  `build_span_vector_index` are shared by `MemoryClient`, `EngineSettings`
  service construction (`api/async_app.py`), and MCP (via `MemoryClient`);
  `ENABLE_SPAN_VECTORS=false` remains default. Legacy SQLite `SpanVectorIndex`
  is retained only for small-scale tests/reference and docs mark it deprecated
  for production. Span sync, outbox reconciliation, readiness status and
  deletion verification are wired into retriever recall, `/health` diagnostics
  helpers, startup reconciliation, client/service deletion workflows and hard
  forget.
- Backup/restore: `backup_metadata` optionally includes derived `lexical` and
  `span_state` SQLite files in a checksummed manifest; `restore_metadata`
  validates/restores them and then invalidates all derived checkpoints,
  outbox rows and deletion verifications (even when restoring an auth-only
  backup with an existing `span_state` target) so stale child spans cannot
  survive or resurrect. CLI passes derived paths automatically.

## P0 — security audit and request budgets

- Added configurable `MAX_MEMORY_TEXT_CHARS` (default 1,000,000) enforced in SDK
  `remember`/`update_memory` and async service create/update; REST creation
  validation maps `ValueError` to HTTP 400, not 500.
- REST (sync legacy + async) and MCP reject over-budget queries with HTTP 400 /
  `ToolError` based on `QUERY_MAX_CHARS`/`QUERY_MAX_TOKENS`; retriever also
  enforces the limits as defense-in-depth. Existing body-size middleware, batch/
  search-k budgets, rate limits, auth/tenant scoping, SSRF-safe webhooks,
  prompt-injection quarantine, telemetry redaction and structured-log redaction
  remain covered by existing security suites and new tests.
- Added regression tests for query/text limits, backup/restore derived-state
  invalidation, model signature mismatch, hard-delete outbox scrubbing,
  cross-tenant span isolation, dead-letter/retry behavior, CAS/fencing/lease
  validation and PostgreSQL batch mutation atomic rollback.

## P1 — retrieval intelligence

- **Genuine independent multi-hop retrieval**: decomposed subqueries are no
  longer merely concatenated into one embedding. `HybridRetriever` issues
  bounded independent subquery searches (own embedding + vector/lexical search),
  entity-conditioned variants for pronoun/missing-entity subqueries, and a
  bounded second-hop alias-resolved variant when candidate evidence reveals a
  fuller canonical name. Results are fused with normalized RRF over main +
  independent arm rankings; new candidates stay in the pool with provenance
  labels in `breakdown.subquery_matches` and `breakdown.multi_hop_fusion`.
  Comparison queries without decomposition no longer add duplicate entity+query
  searches (measured no gain and inflated P95).
- **Entity alias scoring**: resolved canonical aliases give a bounded bonus
  (`<=0.04`) recorded as `entity_alias_bonus`/`entity_aliases`.
- **Evidence-aware diversity**: production result selection uses
  `choose_evidence_aware_order` with configurable near-duplicate threshold
  (`EVIDENCE_DIVERSITY_THRESHOLD`, default 0.98) and soft session caps while
  preserving result count/overflow backfill.
- **Multi-span context/evidence packing**: `select_hierarchy_excerpt` accepts
  authoritative child-span vector character ranges (even when hierarchy node ids
  differ) and packs exact slices with provenance gaps; context assembler pulls
  preferred span ranges from `breakdown.span_evidence`, retries with a smaller
  character budget if the conservative token estimator would overflow, and
  records `char_ranges`/`multi_span_joined`/`span_count`.
- **Held-out actual-data reranker gating calibration**:
  `bench/calibrate_reranker.py --dataset beir-scifact` supports actual local
  BEIR SciFact corpus/queries/qrels with disjoint official train hash split for
  coefficient fit/threshold selection and official test qrels as the held-out
  validation split. Packaged artifact (`bench/calibration/pre_rerank_calibration.json`
  and runtime `src/hippocampai/retrieval/calibration.json`) records dataset file
  SHA-256 hashes, split counts, threshold-selection precision/coverage and
  validation metrics. Current actual run (500 docs, 98 gold, 402 negative
  distractors; 45 fit / 15 threshold / 30 held-out samples): threshold 0.65,
  threshold-selection precision 1.00 at 33.3% skip coverage; held-out Brier
  0.1985, ECE 0.2548, accuracy 0.6333. This is an honest, modest calibration
  (Brier near 0.2, small held-out sample) and not a claim of strong calibration;
  `RERANK_GATING` remains opt-in (`false` default) and the configured
  `RERANK_PRE_CONFIDENCE_THRESHOLD` default is now `None` so enabling gating
  consumes the artifact threshold rather than a hard 0.995 override.
- **Evidence fusion / candidate generation**: RRF provenance is recorded per
  document; fast profile skips subquery expansion; only 19/500 LongMemEval-S and
  63/1,986 LoCoMo queries trigger expansion (22 decomposed + 41 comparison
  without decomposition; the latter only issue alias second-hop variants if
  candidate evidence resolves an alias).

## P1 — performance / throughput / PostgreSQL atomic batches

- **True transactional PostgreSQL batch mutations**: `PostgresMutationStore`
  now declares `batch_mutations_supported=True` and implements
  `begin_create_operations_batch`/`complete_operations_batch` in one PostgreSQL
  transaction with sorted per-memory advisory transaction locks (deadlock-safe),
  full pending/lease/fencing/owner/reserved-version validation, idempotent
  completed records, entity-version updates and contiguous tenant change events,
  rolling the entire batch back on any mismatch. Local disposable PostgreSQL
  integration test (`tests/test_phase38_postgres_batch.py`) verified success,
  idempotent retry and expired-lease/fencing rollback; CI PostgreSQL confirmation
  remains required on the PR.
- **Ingestion micro-optimizations**: precompiled entity/fact/importance/
  relationship/category patterns; sound ASCII per-indicator injection prefilter
  hints and keyword substring topic hints with whole-word category hints;
  shallow categorizer copy preserving caller immutability; lexical
  `MAX(rowid)` eviction check avoiding per-insert `COUNT(*)` scans; linear
  identifier scanner skipping pure-alpha prose with differential property tests;
  batched tombstone lookup at batch reservation; lightweight batch request
  digests and identity hashes instead of serializing full snapshots multiple
  times; missing graph relationship endpoints logged at debug instead of warning.
- **Controlled latency breakdown** (`bench/latency_breakdown.py`, clean commit
  `3d06f44`, artifacts under `docs/benchmarks/phase38-certification/latency/`):
  LongMemEval-S 5-sample disposable subset, 12 queries × 3 repeats, cache cleared
  per query. Default auto-selected reranker device on this Apple host is MPS
  (`mps:0`):

| Mode | P50 ms | P95 ms | P99 ms | Cold first ms | Process CPU % | Rerank calls / pairs | Rerank predict ms |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| default auto (`mps:0`) | 64.7 | 70.1 | 70.3 | 65.7 | 77.2 | 16 / 320 | — |
| explicit MPS idle | 65.2 | 71.6 | 72.8 | 64.8 | 77.4 | 16 / 320 | 323.2 |
| explicit CPU idle | 150.7 | 162.6 | 170.8 | 152.6 | 109.9 | 16 / 320 | 1571.0 |
| CPU + 1 synthetic burner | 145.7 | 156.2 | 157.5 | 133.0 | 109.8 | 16 / 320 | 1481.2 |
| CPU + calibrated gating (`RERANK_GATING=true`) | 47.9 | 160.1 | 160.4 | 133.6 | 103.4 | 7 / 140 | 676.5 |

  Stage P95 (explicit MPS): rerank ~28.6 ms, embedding ~8.5 ms, vector search
  ~7.0 ms, scoring ~9.0 ms, BM25 ~0.7 ms, lexical sync ~0.7 ms, hydrate ~0.5 ms.
  CPU rerank P95 ~119 ms. Thus the dominant steady-state reranker cost is device
  dependent (MPS ~1 ms/pair vs CPU ~4.9 ms/pair); default auto selects MPS here.
  The full LongMemEval-S run still measured P95 218.2 ms despite controlled MPS
  P95 70 ms; this points to production-scale cumulative process state/tail
  (23,867 ingested session memories retained in the in-memory graph, 0.6 GB
  lexical DB, multi-hop tail queries, host/load variance), not simply a fixed
  MPS-vs-CPU inference difference. Phase 37's 207.1 ms was not reproducible as
  an MPS variance artifact under controlled conditions, and the target remains
  unmet pending further production-scale profiling.

## Clean-commit certification (`9a8714c`, `dirty=False`, December 27 2026 artifacts)

Actual-dataset retrieval-only preliminary runs (`LLM_PROVIDER=none`,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, batch 128, local
disposable Qdrant/Redis, Apple M-series, rerank device default auto=`mps:0`).
Raw per-question reports (gzipped), summary CSVs, condensed metrics JSON,
Markdown report and dashboard are under `docs/benchmarks/phase38-certification/`.

| Metric | Phase 37 clean (`f49dffe`) | Phase 38 clean (`9a8714c`) | Target / status |
| --- | ---: | ---: | --- |
| LongMemEval-S Recall@5 | 0.9501 | **0.9522** | >=0.95 **PASS** |
| LongMemEval-S Recall@20 | 0.9904 | **0.9925** | >=0.99 **PASS** |
| LongMemEval complete evidence@5 | 0.9064 | **0.9085** | >=0.90 **PASS** |
| LongMemEval complete session@5 | 0.8894 | **0.8915** | >=0.92 **FAIL** |
| LongMemEval returned-evidence complete@5 | 0.4447 | **0.4468** | separate 0.90 **FAIL** |
| LongMemEval mean context tokens | 3947.5 | **3949.9** | <=4096 **PASS** |
| LongMemEval P50/P95 ms | 70.8 / 207.1 | **83.5 / 218.2** | <=100 **FAIL** |
| LongMemEval ingestion rec/s | 83.0 | **97.9** (intermediate same-code 102.2) | >=100 **FAIL in final clean run** |
| LoCoMo Recall@5 | 0.6119 | **0.6103** | >=0.75 **FAIL** (non-material -0.0016) |
| LoCoMo multi-hop Recall@5 | 0.3569 | **0.3580** | >=0.50 **FAIL** |
| LoCoMo Recall@20 | 0.6809 | **0.6813** | — |
| LoCoMo complete evidence@5 | 0.5682 | **0.5666** | — |
| LoCoMo P50/P95 ms | 44.5 / 54.6 | **49.8 / 61.2** | <=50 **FAIL** |
| LoCoMo ingestion rec/s | 214.6 | **250.7** | >=200 **PASS** |
| Failed queries / samples | 0 / 0 | **0 / 0** | **PASS** |

LongMemEval quality improved slightly (+0.0021 Recall@5, +0.0021 Recall@20,
+0.0021 complete evidence@5, +0.0013 returned-evidence complete@5); LoCoMo recall
is a small non-material regression (-0.0016) with multi-hop slightly improved
(+0.0011) and ingestion improved. Span-vector enabled-vs-disabled full-dataset
measurement was **not run** in this phase (Qdrant span index is implemented and
unit/integration-tested, but full-scale cost/quality remains pending); SQLite
span path is opt-in legacy. P95 remains unmet; LoCoMo multi-hop P95 73.9 ms
overall P95 61.2 ms reflects the remaining tail from decomposed subquery
variants and device/load state.

## Deliverables, migration, rollback, blockers

- Final code HEAD includes metadata restore-target fix `eca412e` (derived
  lexical/span-state targets are rebuildable and overwritten without force while
  still invalidated after restore); benchmark-certified retrieval/ingestion
  code is `9a8714c`. Full local suite: **1427 passed, 30 skipped, 0 failed**;
  ruff/mypy clean (255 source files).
- Tests added: `tests/test_phase38_security_correctness.py` (9 tests),
  `tests/test_phase40_retrieval_intelligence.py` (5 tests),
  `tests/test_phase38_postgres_batch.py` (1 optional live PG integration test).
- ADR: [`ADR/0011-phase38-security-scalable-spans-and-retrieval.md`](../../ADR/0011-phase38-security-scalable-spans-and-retrieval.md).
- Migration/rollback: `docs/MIGRATIONS.md` Phase 38 section; additive config and
  derived SQLite/Qdrant collections only; disabling `ENABLE_SPAN_VECTORS` and/or
  deleting the derived span collection/state file loses only rebuildable child
  span vectors; no auth/mutation/lexical schema migration required.
- Blocked/external: official QA/answer-judge scoring (no LLM credentials),
  LongMemEval-M, full BEIR NFCorpus/FiQA and full SciFact certification, real
  competitor runs (Mem0/Graphiti/Zep/LangGraph/Letta/Cognee/MemOS/Supermemory),
  100K/1M/10M and concurrency 128/256 capacity, ONNX/CoreML/OpenVINO (blocked or
  measured non-dominant on Apple arm64), cloud/SonarQube scheduled runs and
  remote branch-protection/CodeQL re-scan require external services/permissions.
  No claims are made for these suites.
