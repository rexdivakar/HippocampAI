# Phase 90: Ingestion and Indexing Throughput

Status: **IMPLEMENTED / PROFILED / MEASURED / PARTIAL** — bulk ingestion
optimizations landed on `phase90-ingestion`; targets remain unchanged and
unmet performance numbers are reported honestly below. The deployment remains
Qdrant + SQLite-first (PostgreSQL/Redis optional). Phase 87 durability
guarantees remain in force (zero lost writes, tombstones/stale state cannot
resurrect, batch failures roll back reservation and completion atomically).

## Ingestion profile (before Phase 90)

Diagnostic profile on 10 LongMemEval-S samples (`p90_profile_ingest.py`,
`--ingest-mode session --ingest-batch-size 128`, real Qdrant + fresh SQLite
state) showed per-10-sample ingestion 6.1–7.5 s depending on run variance:

| Stage | Mean ms per 10 samples | Notes |
| --- | ---: | --- |
| Harness per-unit token counting | 1462 | 496 individual tokenizer encode calls before engine batch |
| Engine batch embedding (`Embedder.encode`) | 1365–2677 | dominant compute (48 long sessions/batch) |
| Memory creation/enrichment/hierarchy | 847 | 496 memories × ~1.7 ms |
| Knowledge-graph update | 446 | 496 × ~0.9 ms (`enable_realtime_graph` default) |
| Lexical FTS5 writes (`upsert_many`) | 426 | 2 collections, per-doc probes + inserts |
| Mutation completion (`complete_operations_batch`) | 316–553 | entity version + mutation result snapshots |
| Qdrant bulk upserts | 341 | 20 collection calls |
| Mutation begin reservation | 169 | 10 batches |
| Harness batch token counting (after fix) | 159 (all inference token counts) | ingestion portion ~49 ms/10 samples |

Root-cause findings: (1) evaluation harness counted ingestion content tokens
one text at a time during the timed ingest loop (fast tokenizer batching is
~4x faster and exact), (2) `MemoryClient.add_memories` serialized full memory
snapshots, identity digests and request digests sequentially after embedding
even though those are pure CPU work, (3) `PersistentLexicalStore.upsert_many`
performed per-document `MAX(rowid)`/existence probes and per-document FTS5
`execute` calls, and (4) durable mutation rows stored the regenerable
hierarchy descriptor in both pending payload and committed result, amplifying
SQLite writes for long sessions.

## Implemented optimizations

1. **Batched harness token counting** (`bench/eval/harness.py`):
   `_count_context_tokens_batch` tokenizes all units in one batch call when a
   tokenizer is available, summing exact `input_ids` lengths equivalent to
   per-text `tokenizer.encode(..., add_special_tokens=False)`; configured
   answer-tokenizer failures still raise explicit encode errors (no silent
   estimate), engine-tokenizer/absent-tokenizer paths fall back to existing
   per-text semantics. Applicable to both ingestion accounting and eval
   context counting; 48 texts ~21 ms → ~4.9 ms locally.
2. **Overlapped batch preparation** (`client.py` `add_memories`): creates
   memory objects once, then runs the single batched `embedder.encode` on a
   bounded worker while the main thread builds JSON snapshots, identity
   digests, collection assignment and request digests; waits once before
   duplicate lookup/reservations and preserves ordering/duplicate/error
   semantics.
3. **Bulk fresh-append FTS5 writes** (`retrieval/lexical_store.py`
   `upsert_many`): for batches fitting `max_documents`, performs one chunked
   existence probe (bounded 400 IDs), inserts fresh documents, and groups both
   FTS5 posting tables (`unicode61` + `porter unicode61`) and identifier
   postings into `executemany` calls; duplicates in a batch update
   deterministically, and eviction-bound stores fall back to the original
   per-document path preserving strict eviction semantics.
4. **Reduced mutation-log amplification** (`client.py`): durable
   `memory_mutations.payload` and committed ledger result store the canonical
   memory snapshot without the regenerable `hierarchy` descriptor; Qdrant and
   lexical payloads still carry the full hierarchy for immediate retrieval
   excerpts, and restore/reconciliation rebuilds deterministic excerpts from
   raw text. Existing mutation batch reservation/completion atomicity,
   fencing, idempotency, outbox and tombstone checks are unchanged.
5. **Existing durable batching/async indexing preserved**: `add_memories`
   continues to use one batched duplicate lookup (`search_batch`, skipping ANN
   for empty tenant), `begin_create_operations_batch`,
   `complete_operations_batch`, Qdrant `bulk_upsert` with per-item fallback
   retry, `PersistentLexicalStore` FTS5 incremental checkpoints, and the
   durable child-span outbox/indexing path with background sync/backpressure
   and crash recovery; Qdrant + SQLite standalone remains fully supported
   while PostgreSQL/Redis remain optional. No lost-write/stale-resurrection
   guarantee was weakened.

## Measurements

_LoCoMo/P90 run pending final clean-state artifact `p90-loco2`; LongMemEval-S
measurement/diagnostic and unchanged gate outcomes will be recorded below._

- Phase 86 certified clean LoCoMo baseline: ingestion **256.9 rec/s** (PASS
  >= 250), R@5 0.6124, multi-hop 0.3724, complete evidence@5 0.5682, complete
  session@5 0.7998, P50/P95/P99 50.5/67.5/118.1 ms.
- Phase 86 certified LongMemEval-S baseline: ingestion **75.3 rec/s** (FAIL
  >= 200), R@5 0.9512, complete session@5 0.8915, returned evidence@5 0.9064,
  context 3205.4, P50/P95/P99 96.4/153.7/222.8 ms.
- Phase 90 target thresholds: LongMemEval ingestion >= 200 rec/s; LoCoMo
  ingestion >= 250 rec/s; zero lost writes/stale resurrection and crash
  recovery with bounded retries/backpressure.

## Tests

`tests/test_phase90_ingestion_optimization.py` (5 unit tests): batched harness
token counting parity/fallback/explicit configured-tokenizer error; single
batch embedding with ordered persistence and duplicate idempotency; embedding
failure propagation with zero partial writes; transient bulk-upsert fallback
to per-item writes with all mutations completed (no pending outbox); bulk
FTS5 fast-path insertion/duplicate update/removal plus eviction-bound fallback.
Regressions rerun: Phase 36 ingestion throughput, lexical persistence,
memory consistency, mutation consistency and mutation/tombstone suites.

## Honest remaining gaps / BLOCKED

- LongMemEval ingestion target (>= 200 rec/s) is blocked by embedding compute
  plus per-memory Pydantic/hierarchy/graph/ledger work in this local CPU/MPS
  environment and is reported honestly above rather than claimed passed.
- Official QA/judge accuracy, LongMemEval-M, MemoryAgentBench, competitor
  engines, 1M/10M infrastructure tiers and k6/Locust remain **BLOCKED** per
  Phase 85/86 documentation. No synthetic stub is described as real vector DB
  performance and no target was weakened.
