# Phases 25–29 Implementation and Validation Report

Baseline: `c943a7dce4f0ade07f6b16fb3ed552656b989009`.

## Phase 25 — matched ablation and profiling

`bench/ablation.py` provides a loopback-only, disposal-safe harness with:

- vector-only, keyword-only, hybrid (rerank on/off), graph (on/off), telemetry (on/off)
- candidate budgets 10/20/40/100/200 and cross-encoder caps 5/10/20/40/100
- cold vs warm lexical index, short vs long chunks, SQLite vs PostgreSQL metadata,
  local vs Redis cache, and Phase 29 lexical/profile/Qdrant-sparse comparisons
- stage timings, CPU, RSS, tracemalloc growth, Qdrant/embed/rerank counters,
  and cProfile artifacts (collections cleaned up in `finally`)

Smoke run evidence (local 10-CPU macOS, BGE-small-en-v1.5 + MiniLM reranker,
disposable collections and SQLite state):

- synthetic ingestion: 36 records, 20.48 ops/s, P50 20.58 ms, 72 Qdrant requests
- vector-only 100% Hit@5 / P50 54.81 ms; keyword-only 100% Hit@5 / P50 4.80 ms
- hybrid no-rerank 100% Hit@5 / P50 66.78 ms; hybrid + rerank 100% Hit@5 / P50 41.37 ms
  (balanced profile initially reranks <=10 candidates; MRR@5 0.750 -> 1.000)
- rerank caps 5–100 all 100% Recall@5/MRR@5 on this synthetic set; cap 5 P50 33.15 ms
- lexical backend smoke: rank-BM25 keyword P50 4.81 ms, FTS5 keyword P50 4.56 ms,
  both 100% Recall@5; Qdrant sparse lexical P50 1.04 ms/P95 9.80 ms, 100% Recall@5,
  MRR@5 0.667 on the disposable sparse collection (left untouched/removed)
- balanced profile P50 43.55 ms (10 rerank pairs/q); deep 106.97 ms (36 pairs/q)

Bottleneck identified before optimization: cross-encoder scoring (~100+ ms/query at
100 candidates on the research workload) plus synchronous SQLite lookup overhead per
candidate. These measurements drove Phases 29 changes (adaptive rerank caps, lazy/batched
reranker, bounded feedback prefetch, normalized RRF and cross-arm calibration).

> Smoke numbers are single-run local API timings, not production capacity guarantees.
> Official licensed/credentialed LongMemEval/LoCoMo/leaderboard runs remain external
> credentialed work; the published reference metadata hash was verified locally.

## Phase 26 — mutation consistency

- migration `0004_mutation_leases` for SQLite/PostgreSQL
- atomic version reservation with `expected_version`, operation claiming, leases,
  fencing tokens, conditional transitions, stale restoration from committed snapshots,
  idempotent duplicate completion
- PostgreSQL advisory transaction locks prevent deadlocks across processes
- field-level access stats in durable `memory_access` state (atomic update, no
  snapshot/payload overwrite)
- coordinated batch ingestion with durable `memory_batches` progress, canonical request
  digests, precomputed embeddings, in-batch/persisted duplicate detection, partial-failure
  reporting and `BatchPartialFailureError`

Validation: `tests/test_phase26_mutation_consistency.py` (10 passed) and
`tests/test_phase26_integration.py` (5 passed, including multiprocess SQLite/PostgreSQL
same-expected-version updates).

## Phase 27 — verifiable forgetting

- staged hard-forgetting workflow with 8 retryable, restart-safe stages
- durable deletion modes: logical delete, retraction, expiration, quarantine,
  deleted/hard forgotten
- content scrubbing from mutation payload/results, committed snapshots, batches,
  tombstones, jobs, exports, lifecycle state, telemetry, caches, provenance and graph
- reverse provenance index (`provenance_forward`/`provenance_reverse`) with legacy
  fallback, paginated orphan reconciliation
- content-free tombstones/audit preserved; admin diagnostics restricted to safe fields
- canary-string tests across live layers

Validation: `tests/test_phase27_forgetting.py` (8 passed).

Limitation: immutable backups and external exports already copied outside the engine
cannot be rewritten by an in-process scrub; deletion workflows record a backup note and
verification canary, and operators must expire/replace immutable backups under their
retention policy. Exported artifacts managed by the engine are scrubbed.

## Phase 28 — unified architecture

- canonical `core/contracts.py` (`EngineSettings`, `RetrievalSettings`, repository
  protocols) shared by SDK, async client/service, backends, REST and MCP
- durable append-only feedback events with transactional aggregation and multiprocess tests
- incremental truthful-maintenance persistence + cross-process generation refresh
- retention manager refreshes policies from the durable store
- cross-interface contract matrix with tenant isolation, optimistic/idempotency/delete
  retry and shared feedback/TMS/retention/lifecycle state

Validation: `tests/test_phase28_architecture.py` (6 passed),
`tests/test_phase28_contracts.py` (3 passed).

## Phase 29 — high-performance retrieval

- SQLite FTS5 lexical backend (`BM25_BACKEND=fts5|auto|rank-bm25`) and evaluated
  Qdrant sparse lexical vectors via `bench/ablation.py`
- bounded tenant lexical cache by tenant/bytes/document counts; incremental
  add/update/remove; per-tenant paginated rebuild; durable write-version tracking
- fast/balanced/deep profiles with adaptive candidate/rerank budgets, confidence rerank
  escalation, exact identifier extraction/matching, normalized RRF with separate depth
  and constant, cross-arm score calibration, diversity/session caps, `TOP_K_FINAL`
- lazy/batched/device-aware/bounded-concurrency reranker and `ENABLE_RERANKING`
- tenant-filtered bounded graph BFS with node/edge/depth/time budgets
- candidate-scoped indexed tombstone/TMS visibility checks + replenishment to k
- bulk feedback score prefetch, skip re-embedding unchanged text, batch duplicate
  queries via Qdrant `query_batch_points`, ingestion semaphore backpressure,
  prospective top-k budget, durable cache generation tests

Validation: `tests/test_phase29_retrieval_performance.py` (15 passed) plus existing
retrieval/security suites.

## Phase A–F continuation (PR #95 review follow-up)

Later follow-up work on the same PR (migration head `0005`) is recorded in
[`PHASE_A_F_EVIDENCE.md`](PHASE_A_F_EVIDENCE.md) and
[`ADR/0002-retrieval-performance-and-lexical-change-tracking.md`](../../ADR/0002-retrieval-performance-and-lexical-change-tracking.md).
Highlights: persistent FTS5 lexical store with durable tenant versions/change log
and incremental catch-up (zero steady-state full-corpus scrolls), routed
single-collection search, bounded balanced rerank budgets with calibrated gating
and safer exact-identifier bypass, duplicate collapse + session diversity with
overflow backfill, batched SDK/REST ingestion, and fair cache-cleared before/after
benchmarks plus cache-hit, scale, mixed, concurrency and profiling artifacts.
