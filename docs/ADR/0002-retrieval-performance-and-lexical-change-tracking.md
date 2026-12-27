# ADR 0002 — Retrieval performance, persistent lexical change tracking and benchmark fairness

Status: Accepted (PR #95 branch, pending CI verification)
Date: 2026-12-27

## Context

PR #95 review requested Phase A–F follow-up: repair CI baseline defects, make
reranking/lexical indexing/routing/ingestion measurably faster without losing
retrieval quality, and publish honest before/after evidence on matched hardware,
models and corpora. Initial review findings included:

- LongMemEval-S query P95 above the 100 ms objective on balanced retrieval, with
  cross-encoder work dominating and two-collection fanout plus per-query FTS
  cache rebuild pressure.
- Persistent lexical state was in-memory/rank-bm25 or a non-durable cache, so
  cross-process writes required full rebuild or risked stale rankings.
- Sequential `remember` ingestion embedded each record separately and issued
  per-record Qdrant search/upsert calls (~18–36 records/s local).
- Warm/repeated benchmark reports could be mistaken for cache misses because
  reranker scores and service query results persisted across repeats.

Constraints preserved: Qdrant remains authoritative; tenant isolation and
durable mutation/version invariants remain; SDK/REST public contracts stay
backward compatible; no benchmark-specific answers, hardcoded queries, bypassed
safeguards, or cache-hit-only latency claims.

## Decisions

### 1. Durable tenant versions + bounded persistent FTS5 lexical store

- Add migration `0005_lexical_change_tracking` (`memory_tenant_versions`,
  `memory_change_log`) on SQLite and PostgreSQL. Every committed mutation records
  a monotonic per-tenant version and bounded change event.
- Add `PersistentLexicalStore` (SQLite FTS5, tenant+collection scoped) with:
  - durable change application (`apply_changes`), exact identifier postings,
    bounded document count, transactional upserts/deletes, compaction;
  - derived `LEXICAL_DB_PATH` (default beside metadata DB) and bounded page
    cache (`LEXICAL_CACHE_KIB`, default 32 MiB); mmap and small-DB page warming
    limit first-query disk-fault tails without exceeding the cache bound;
  - bootstrap/recovery via one bounded Qdrant scroll per collection, then
    steady-state recall reads only changed document IDs from `memory_change_log`
    (no full-corpus scans);
  - two-phase search that fetches payload snapshots only for the final bounded
    page rather than every FTS candidate row;
  - automatic disable for in-memory Qdrant fixtures to preserve legacy tests.
- Default `BM25_BACKEND=auto` (persistent FTS5 when available); direct
  `HybridRetriever` constructor default remains `rank-bm25` for compatibility.

### 2. Routing, profile budgets and reranking

- Query routing sends explicit preference/advice cues to preferences, factual
  keywords or factual interrogatives to facts, and truly ambiguous/terse queries
  to both collections for safe fanout; mixed cues search both. Stem matching
  ignores single-character fragments to avoid possessive false positives.
- Balanced profile keeps configured `TOP_K_QDRANT` candidate depth (recall
  safety) and reranks the top `max(10, 3*k)` candidates (bounded by
  `RERANK_MAX_CANDIDATES`, balanced cap 25) in one confidence-gated pass with the
  configured pair-token budget (default 128; truncation shortening below 128
  regressed preference evidence on all-fact corpora).
- Reranker defaults: pair tokens 128, queue timeout 50 ms, deadline 150 ms,
  concurrency 1, lazy load/preload readiness, PyTorch CPU threads 1
  (`TORCH_NUM_THREADS`), optional device/ONNX/OpenVINO/INT8 hooks with explicit
  fallback to torch (no unverified backend speedups claimed).
- Confidence gating uses the packaged validated pre-rerank calibration artifact
  and retrieval features (top score, margin, exact match, query coverage,
  identifier presence) rather than raw cross-encoder logits. Exact-identifier
  bypass requires the **fused-score top candidate** itself to carry the exact
  identifier plus sufficient calibrated confidence; multiple memories sharing an
  identifier still rerank.
- Exact identifier/quoted phrase matches receive a stronger bounded final boost
  (0.35) so an exact identifier can override semantic decoys lacking it.
- Duplicate chunks collapse before rerank. Default soft session diversification
  keeps one best chunk per session for normal queries (ceil(k/2) for comparison
  cues) with overflow backfill when there are too few distinct sessions to fill
  the page. Explicit `max_per_session` overrides remain strict (including 0).
- Vector ANN and lexical lookup within a collection run sequentially on the
  collection worker; collection-level parallelism remains bounded by
  `RETRIEVAL_SEARCH_WORKERS`. This avoids GIL/HTTP contention tail latency while
  keeping multi-collection fanout parallel. Empty typed collections are skipped
  with TTL-cached existence checks.

### 3. Ingestion batching

- `MemoryClient.add_memories` now embeds the whole request once, performs one
  batched ANN duplicate lookup per collection, handles within-batch duplicate
  identities, reserves durable mutation versions per item, bulk-upserts per
  collection, batches persistent lexical upserts, and preserves graph/TMS/metrics
  hooks. `LocalBackend.batch_remember` groups by owner/session into that path.
- The REST `/v1/memories/batch` route remains the public batch ingestion path and
  is benchmarked as `mode=rest_batch`; SDK batch is `mode=sdk_add_memories_batch`.
  Sequential single-record paths remain supported and measured separately.
- MutationStore sets WAL mode once at schema creation and uses
  `PRAGMA synchronous=NORMAL` on write connections (transactional consistency
  retained; removes per-item fsync overhead). Batch provenance indexing skips
  unnecessary reads for new UUID memories with no lineage references.

### 4. Benchmark fairness

- `bench/perf_benchmark.py` clears reranker and service query caches before and
  between `warm_unique` repeats; the separate `repeated_queries` /
  `cache_hit_repeat` pass is reported only as cache-hit evidence.
- Tracks cover public SDK and REST paths, smoke/synthetic-research/held-out,
  fixed LongMemEval-S 6-question subset (explicitly non-official and
  statistically limited), mixed fact/preference workloads (95/5, 80/20), scale
  tiers (`--scale N`), concurrency (`--concurrency N`) and batch ingestion.
- Evidence IDs are stable stored `session_id`/`id_map`, never text matching.
- `bench/phasef_report.py` renders before/after rows only from measured
  `perf.json` files, labels six benchmark tracks and competitor fairness
  limitations, and never claims unavailable competitor results.
- Before measurements run in a detached `ac72bca` worktree using the same
  harness, models, data, hardware and disposable collections.

## Consequences and rollback

- Positive: steady-state recall performs zero full-corpus scrolls, incremental
  lexical changes are durable across processes, query P95 and ingestion rate
  improve on measured local workloads, and benchmark artifacts distinguish cache
  misses from cache hits.
- Tradeoffs: persistent lexical DB adds a derived file and bounded cache/page
  warm cost; balanced profile reranks up to 15 candidates at k=5 with the configured pair-token
  budget (default 128); default soft session cap changes
  result diversity unless overridden.
- Rollback of migration 0005 is documented in `docs/MIGRATIONS.md`: stop
  writers, back up metadata, apply down SQL (destructive opt-in), leave/delete
  the derived lexical cache, and never delete Qdrant or tenant metadata during
  rollback. Lexical DB loss is recoverable by one bootstrap from Qdrant.
- Optional ONNX/OpenVINO/INT8 backends remain opt-in; local blockers are recorded
  in `docs/PHASE_A_F_EVIDENCE.md` and `bench/eval_reranker_backends.py`.

## Alternatives considered

- Keeping only in-memory BM25 with version polling: rejected because cross-process
  incremental coherence and restart recovery required full rebuilds.
- Searching both typed collections for every query: rejected due to measured
  fanout latency and cross-collection ranking interference; single routing plus
  fallback/empty checks preserves coverage.
- Using raw cross-encoder logits as a gate or globally reweighting rerank over
  similarity: rejected because calibration validation and category diagnostics
  showed the former skipped needed reranks and the latter regressed temporal
  evidence recall.
- Relying on cache-hit latencies or hardcoding query/keyword answers: rejected
  as benchmark-specific shortcuts; warm-unique cache clearing and category
  holdout checks are enforced instead.
