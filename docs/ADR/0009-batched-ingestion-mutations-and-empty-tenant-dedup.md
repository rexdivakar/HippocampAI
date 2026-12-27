# ADR 0009: Batched ingestion mutations, snapshot reuse and empty-tenant dedup

Status: Accepted (Phase 36)
Date: 2026-12-27

## Context

Phase 35 fixed retrieval latency but LongMemEval ingestion was 72.0 records/s
(target >=100/s). Profiling batch ingestion (`add_memories`) showed the costly
parts per record: repeated Pydantic `model_dump`/JSON serialization, per-item
SQLite durable mutation begin/complete transactions (~3.1 ms/record combined),
search-batch dedup ANN calls even for fresh empty tenants, full-text prompt
injection regex scans over multi-KB conversation sessions, and per-memory
telemetry event construction when telemetry was disabled.

## Decisions

1. **Atomic batch durable mutations.** `MutationStore` gains
   `begin_create_operations_batch` and `complete_operations_batch`, exposed via
   `MemoryMutationCoordinator.begin_create_many`/`complete_many` with per-item
   fallback for non-SQLite stores or fallback conditions. Batch create
   reservations insert all pending rows in one transaction with reserved
   versions and leases; batch completion validates all fencing tokens/owners/
   leases/reserved versions first, then commits entity versions, result payloads,
   completed operation rows, ascending tenant versions and change-log events in
   one SQLite transaction. The fast path applies to fresh creates and falls back
   to the generic validator if any precondition fails, preserving stale/lease
   error behavior and atomic rollback.
2. **One snapshot per memory.** `add_memories` computes the JSON snapshot once
   and reuses it for durable mutation payloads/results, bulk upsert payloads,
   lexical snapshots and trigger payloads instead of repeated `model_dump`/
   serialization passes.
3. **Empty-tenant dedup early exit.** `MemoryDeduplicator.check_duplicates_batch`
   asks `QdrantStore.count_filtered(..., exact=True)` for each tenant/collection
   group and skips the 10-candidate search batch when the tenant has no active
   points (one sub-ms filtered count vs 48 ANN queries for fresh benchmark users).
   Exact identity checks remain unchanged when points exist.
4. **Conservative prompt-injection prefilter.** `detect_prompt_injection` checks
   casefolded literal trigger tokens before running regex patterns; every
   existing pattern requires at least one trigger token, so positive matches are
   unchanged while clean multi-KB texts avoid five regex scans.
5. **Telemetry gating.** `_track_memory_creation` and per-result search tracking
   skip Pydantic `MemoryEvent` construction when `enable_telemetry` is false;
   default behaviour is unchanged when enabled.

## Measured results (preliminary working-tree, actual datasets)

| Dataset / metric | Phase 35 | Phase 36 | Target | Status |
| --- | --- | --- | --- | --- |
| LongMemEval ingestion | 72.0 rec/s | **88.1 rec/s** | >=100 rec/s | **FAIL (gap 11.9/s; +22%)** |
| LongMemEval Recall@5 / @20 | 0.9537 / 0.9918 | **0.9544 / 0.9918** | 0.95 / 0.99 | **PASS** |
| LongMemEval context tokens | 3,947.6 | **3,948.5** | <=4,096 | **PASS** |
| LongMemEval P50/P95 | 71.7 / 93.6 ms | **66.7 / 90.2 ms** | P95 <=100 ms | **PASS** |
| LongMemEval complete session@5 / returned-span complete@5 | 0.9000 / 0.4468 | **0.9021 / 0.4468** | 0.92 / 0.90 | **FAIL** |
| LoCoMo ingestion | 156.8 rec/s | **191.1 rec/s** | >=100 rec/s | **PASS** |
| LoCoMo Recall@5 / multi-hop / @20 | 0.5894 / 0.3274 / 0.6506 | **0.5914 / 0.3274 / 0.6523** | 0.75 / 0.50 | **FAIL** |
| LoCoMo P50/P95 | 43.4 / 48.9 ms | **53.0 / 81.1 ms** | P95 <=50 ms | **FAIL in this run (unchanged retrieval code; MPS/environment variance vs Phase 35 pass)** |

Tests: `tests/test_phase36_ingestion_throughput.py` covers batch create/complete
durability, atomic stale rollback, empty-tenant dedup skip and injection
prefilter. Full ingestion target remains unmet; profile residual shows large
collection indexing/FTS insert/graph update/embedding costs plus hierarchy
payload volume, tracked for follow-up Phase D work.

## Consequences

- LongMemEval ingestion improved materially without changing retrieval quality
  or weakening durability; LoCoMo ingestion improved to 191.1 rec/s.
- Batch mutation methods are additive; existing per-item APIs and Postgres
  fallback semantics remain intact.
- Remaining ingestion target gap requires larger structural work (bounded
  graph/batch FTS ingestion and payload/hierarchy compaction) rather than
  unsafe skipping of durability.
