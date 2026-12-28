# 0010 — Phase 37 correctness invariants, lexical checkpoint CAS and opt-in child-span vectors

Date: 2026-12-27
Status: Accepted

## Context

Phase 35/36 introduced persistent lexical checkpoints, tenant-token FTS,
batched durable mutation transactions and compact payloads. Audits found four
correctness hazards: token-budget harness coverage only scored the first
document and validated unformatted line sums; write paths could advance lexical
checkpoints without proving contiguous mutation history; the prompt-injection
prefilter could miss flexible/Unicode whitespace matches; and partial batch
fallbacks/writes could leave pending operations with inconsistent completion
semantics. Retrieval quality also needed improved lexical fusion and selective
query adaptation without raising global rerank latency budgets.

## Decisions

1. **Harness accounting** scores all selected documents at the true cutoff and
   validates against the exact serialized answer context (`- text` lines),
   trimming to the hard token budget and reporting explicit within-budget and
   serialized-token fields.
2. **Lexical checkpoints advance only through contiguous mutation-event
   application** in one SQLite transaction with expected-previous-version CAS.
   Documents and checkpoint roll back together on conflict/crash/gap. Direct
   write-path checkpoint marking is removed; `finalize_lexical_write` initializes
   fresh tenants only after proving complete contiguous event history, exact
   local snapshot IDs per collection and matching Qdrant active counts. Legacy or
   unverifiable tenants fall back to one atomic full bootstrap snapshot.
3. **Prompt-injection prefilter semantics are identical to full regexes**:
   Unicode/flexible whitespace uses the same regex/IGNORECASE prefilter; ASCII
   text may use a lowercased no-IGNORECASE fast path because it is exactly
   equivalent for these ASCII patterns. Property/differential tests guard it.
4. **Batch completion is idempotent for completed records and atomic for pending
   batches**; non-batch/PostgreSQL coordinator fallback compensates partial
   reservations before re-raising, and client partial write failures complete
   successes before raising failures. SQLite has a transactional batch fast path;
   true PostgreSQL batch transactions remain a P1 follow-up rather than being
   claimed implicitly.
5. **Lexical FTS5 fusion uses per-document maximum normalized BM25 strength**
   across exact and Porter-stemmed tables instead of adding correlated
   reciprocal ranks, with exact identifier matches explicitly boosted.
6. **Deterministic query planning is local and selective**: decomposition,
   comparison/multi-hop cues, entities/aliases, temporal/update cues and
   evidence-aware ordering; only explicit comparison queries get deeper rerank
   caps, while conjunctive decomposition expands lexical/dense query text at
   the balanced 20-pair default so non-comparison P95 is not inflated.
7. **Child-span vectors are an opt-in derived SQLite index** (`ENABLE_SPAN_VECTORS`
   default false; separate file) with tenant/collection scoping, exact offsets
   and SHA-256, batch embedding, transactional replacement, lifecycle sync and
   preferred multi-span excerpt provenance. Single-span memories rely on parent
   vectors. Session-neighbour candidate expansion was measured to regress LoCoMo
   and stays off by default.

## Consequences

Correctness no longer depends on write ordering or stale checkpoints; persistent
lexical state can be verified or rebuilt deterministically. Retrieval improves
lexical quality and multi-hop query handling without global latency budget
increases, while span-vector indexing is available for deployments that accept
its ingestion cost. Explicitly documented tradeoffs and negative results remain:
LoCoMo/LongMemEval completeness, returned-evidence excerpt completeness and
ingestion targets still miss where listed in the Phase 37 certification artifacts.
Rollback for schema/feature additions is additive/behavior-only as documented in
`docs/MIGRATIONS.md`.
