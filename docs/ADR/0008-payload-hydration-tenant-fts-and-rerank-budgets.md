# ADR 0008: Payload hydration, tenant-partitioned FTS, deterministic span excerpts and rerank budgets

Status: Accepted
Date: 2026-12-27

## Context

Earlier retrieval changes hardened quality and evidence accounting but left
large latency gaps: LongMemEval P95 433 ms (target ≤100 ms) and LoCoMo P95
103 ms (target ≤50 ms). A later revision also added a canonical hierarchy descriptor and
rehydrated full payloads for every candidate. Profiling found five root causes:

1. `_search_collection` passed the inverted `include_payload` flag, so Qdrant
   vector searches transported full payloads (including long session text and
   hierarchy) even when the persistent lexical snapshot could hydrate them.
2. Lexical snapshots duplicated full raw `text` and derived `hierarchy` JSON in
   SQLite; candidate hydration parsed megabytes per query. Full-text FTS5 search
   also scanned postings across all tenants before filtering `user_id`, making
   lexical lookup scale with total corpus size rather than tenant size.
3. Long results were excerpted for every reranked candidate before final
   top-k selection, and every missing hierarchy descriptor triggered a lazy
   Qdrant round trip for all returned long results.
4. Cross-encoder budgets counted only document preview chars; long questions
   (for example LongMemEval `single-session-assistant`) pushed total pair tokens
   far above the intended budget and made P95 latency query-length dependent.
5. `ENABLE_TELEMETRY=false` was not a `Config` field and per-result search event
   tracking built Pydantic events for every returned memory; ingestion lexical
   writes also left the sync checkpoint uninitialized, forcing a slow Qdrant
   scroll bootstrap on each tenant's first recall.

## Decisions

1. **Correct candidate hydration.** Vector ANN requests `with_payload=False`
   whenever the persistent lexical snapshot store is available and hydrates
   candidates from bounded SQLite snapshot batches with Qdrant `get_many`
   fallback only for missing snapshots. Tests pin the no-payload request.
2. **Compact lexical snapshots and tenant-partitioned FTS5.** Lexical snapshots
   store neither raw `text` (reconstructed from the dedicated column) nor the
   derived `hierarchy` descriptor. Both FTS tables index a deterministic
   per-(user, collection) `tenant_token` column, and queries include a
   tenant-token FTS filter before ranking; `lexical_docs` gains `tenant_token`
   with automatic self-healing schema migration (`PRAGMA user_version = 2`)
   and FTS rebuild. `migrate_snapshot_payloads`/`compact` strip legacy
   duplicated fields.
3. **Write-path lexical checkpoints and collection recreation safety.** Batch
   and single-memory writes record the payload snapshot and advance the tenant
   lexical sync checkpoint at the durable write version, eliminating cold
   first-query scroll bootstraps while preserving mutation-event sync for
   external/cross-process writes. If this process observes a Qdrant collection
   being newly created (external delete/recreate), the next write consumes that
   renewal marker and deletes stale derived lexical rows for that collection
   before inserting fresh snapshots.
4. **Deterministic final-result excerpts.** Excerpting happens only after final
   top-k/diversification selection. If a candidate payload has a stored
   hierarchy descriptor it is validated and used; otherwise the same canonical
   span builder deterministically derives character offsets/node IDs directly
   from raw text without a per-query hierarchy fetch. Stored descriptors remain
   available via `get_memory_hierarchy`/backfill.
5. **Bounded rerank budgets.** Defaults become `TOP_K_QDRANT=80`,
   balanced rerank budget `RERANK_BALANCED_MAX_CANDIDATES=20`,
   `RERANK_MAX_PAIR_TOKENS=64` (document preview budget) and
   `RERANK_MAX_QUERY_CHARS=160` (query cap), with cache keys including the query
   budget and model name. Deep/quality overrides remain configurable
   (`RERANK_BALANCED_MAX_CANDIDATES=60`, `RERANK_MAX_PAIR_TOKENS=128`,
   `TOP_K_QDRANT=200` restore an earlier revision depth). `RERANK_DEADLINE_MS=150` stays.
6. **Honorable telemetry/config.** `ENABLE_TELEMETRY` is a real `Config` field;
   `MemoryClient(enable_telemetry=None)` follows config, traces are disabled
   when off, and per-result search tracking is skipped. `run_eval` CSV and
   metrics now include per-question retrieval profile/rerank diagnostics and
   provenance records all latency-affecting knobs.

## Measured tradeoffs (preliminary working-tree, actual datasets)

- LongMemEval-S full 500: Recall@5 0.9537 (≥0.95 PASS), Recall@20 0.9918
  (≥0.99 PASS), complete evidence@5 0.9128, complete session@5 0.9000 (<0.92),
  context 3,947.6 tokens, P50/P95 71.7/93.6 ms (≤100 PASS), ingestion 72.0
  rec/s (<100 FAIL). Returned-span evidence accounting: recall 0.5840, complete
  0.4468.
- LoCoMo full 1,986: P50/P95 43.4/48.9 ms (nominal ≤50 PASS; 95% CI upper
  50.31 ms), Recall@5 0.5894 (FAIL 75%; an earlier revision depth override yields ~0.686 at
  ~99 ms P95), multi-hop Recall@5 0.3274 (FAIL 50%), Recall@20 0.6506,
  complete evidence@5 0.5469, context 482.9 tokens, ingestion 156.8 rec/s
  (≥100 PASS). Quality/depth preset is documented rather than silently kept as
  default: the default trades LoCoMo recall for meeting latency targets.
- ONNX/CoreML: manual torch.onnx export succeeds, but ORT CPU inference is
  ~1.2-1.9 s per 60 pairs (vs ~50-100 ms MPS), CoreML EP fails dynamic graph
  execution and is ~0.73 s on fixed 32×128; `optimum` import still fails against
  transformers 5.27.1 (`get_parameter_dtype`/`is_offline_mode`). Not enabled.
  torch INT8 remains unsupported on this Apple arm64 environment.

## Consequences

- Retrieval latency is dominated by balanced cross-encoder inference again
  (~40-60 ms LongMemEval, ~15-20 ms LoCoMo) rather than payload hydration/FTS.
- Existing lexical DBs self-heal on open and can be compacted; no destructive
  migration is required.
- LoCoMo recall target remains unmet under the latency-first default; multi-hop
  and long-document returned-span evidence remain tracked follow-up gaps.
- Ingestion throughput is still below the LongMemEval 100 rec/s target and
  needs write-path optimization follow-up.
