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

Full LoCoMo (10 samples / 1,986 questions), clean disposable SQLite state +
fresh Qdrant collections (`p90-loco2`), plain eval (no profiler):

| Metric | Phase 86 certified baseline | Phase 90 clean-state run | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Ingestion records/s | 256.9 | **251.4** | >= 250 | **PASS** (within run variance) |
| Recall@5 | 0.6124 | 0.6140 | >= 0.85 (eng) | FAIL (above baseline) |
| Multi-hop/complete evidence@5 | 0.3724 / 0.5682 | 0.5702 complete evidence | >= 0.80 | FAIL |
| Complete session@5 | 0.7998 | 0.8008 | >= 0.85 | FAIL |
| Mean context tokens | 495.4 | 495.2 | — | stable |
| P50/P95/P99 ms | 50.5/67.5/118.1 | 37.1/67.7/99.9 | P95 <= 50 | FAIL in this run (run-to-run variance disclosed; Phase 88 clean full run measured 48.3 ms) |
| Failed samples/queries | 0/0 | 0/0 | 0 | PASS |

LongMemEval-S diagnostic slice (first 50 samples / 50 questions, fresh
state, `--ingest-mode session --ingest-batch-size 128`, `p90-lme50`): ingestion
**83.6 rec/s** (29.13 s for 2,436 records; +11% vs Phase 86 full baseline
75.3 rec/s), 0 failed samples, peak RSS 2678.8 MB, P50/P95 79.2/104.0 ms,
mean context 3063.2 tokens; retrieval quality on this slice is diagnostic
only (R@5 1.0, complete returned@5 0.98) and not comparable to the full-500
gates. The full LongMemEval ingestion target **>= 200 rec/s remains UNMET**
(83.6 rec/s on this slice; full-set Phase 88 diagnostic 67.7 rec/s). Root
cause: embedding compute (~50% of ingest time on this hardware), ~1.7 ms per
memory creation/enrichment/hierarchy, graph updates (~0.9 ms each) and
durable ledger writes; harness token counting was reduced from ~1.46 s to
~0.05 s per 10 samples with exact batch parity, and bulk FTS5/overlap/ledger
snapshot changes reduced repeated work, but not enough to close the 2.4x gap.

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
