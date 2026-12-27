# ADR 0003: Distributed lock indexes, lexical checkpoint safety and lifecycle canonicalization

Status: Accepted (implemented on Phase 28 branch, locally tested)
Date: 2026-12-27
Context: Production correctness hardening for Qdrant distributed locking,
persistent lexical synchronization, background lifecycle maintenance and the
actual-dataset CI benchmark gate.

## Decisions

1. **Lock collections carry required payload indexes.** The shared
   `{collection_facts}_locks` collection is created/upgraded idempotently with
   `holder` (keyword) and `beat` (integer) payload indexes before any filtered
   `set_payload` acquisition/heartbeat/takeover operation. Initialization is
   serialized per process and tolerates concurrent external initializers.
   Lock acquisition validates Qdrant server >= 1.16 before use. Strict-mode
   filtering therefore works without weakening filters or disabling strict
   mode.
2. **Lexical fetch failures never imply deletion.** Changed-point recovery
   returns an explicit fetch-success flag. A network/backend error aborts
   incremental synchronization and leaves the durable lexical checkpoint at the
   previous applied version for retry. Mutation versions must be contiguous;
   duplicate/gapped versions fall back to a bounded explicit bootstrap snapshot
   instead of advancing a partial checkpoint.
3. **Lifecycle maintenance delegates to canonical services.** Scheduler and
   Celery maintenance tasks call canonical client/service decay, consolidation,
   deduplication and coordinated expiration paths instead of raw Qdrant deletes
   or no-op placeholders. Global lifecycle scans use paginated collection
   scrolling and skip protected/pinned/legal-hold/archived/quarantined records.
   Durable cross-run checkpoints for interrupted global jobs remain a documented
   follow-up.
4. **Reranker budgets preserve candidate tails.** Bounded cross-encoder reranking
   only reorders the selected prefix; remaining fused candidates are retained
   with zero rerank contribution to preserve top-k recall after filtering and
   diversity rules. Duplicate-text collapse records duplicate IDs, session IDs
   and provenance sources in result breakdown for auditability.
5. **Benchmark gates enforce exact provenance identity.** Gates require matching
   engine, ingestion mode, dataset SHA-256, sample/question minimums, fairness
   track, full-scope rejection and failure limits. Explicit QA evaluation fails
   if the required answer/judge LLM is unavailable; retrieval-only runs require
   `--no-qa`. The PR benchmark workflow runs both BM25 sanity and a small actual
   BEIR SciFact slice through native HippocampAI.

## Consequences

- Strict-mode Qdrant cloud write locks can use the same atomic conditional
  update protocol as local Qdrant.
- Transient Qdrant failures during lexical sync are retried without silent
  deletion or checkpoint corruption, at the cost of temporary staleness until a
  successful sync/bootstrap.
- Background maintenance now has real behavior through shared lifecycle paths;
  operators should size paginated scans and dedup/consolidation runs for large
  tenants, and durable job-level checkpoints are still future work.
- Retrieval keeps fusion-recovered candidates when reranking budget is small;
  rank order still favors reranked candidates, while non-reranked tail acts as
  recall backfill.
- CI remains PR-efficient (only relevant paths) while adding a real native
  HippocampAI benchmark regression gate; scheduled full suite automation remains
  documented as follow-up/blocked by runner cost.
