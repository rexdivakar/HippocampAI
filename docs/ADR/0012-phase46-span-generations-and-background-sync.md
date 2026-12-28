# ADR 0012 — Background child-span sync, streaming generations and shared PG coordination

Status: Accepted (Phase 46)

## Context

Phase 38 made the Qdrant child-span index durable and tenant-filtered, but recall
still called synchronous change-log sync (which could rebuild an entire scope),
rebuilds materialized all documents/spans in memory and embedded them at once,
and delete+upsert replacement had no published-generation boundary for stale
workers. SQLite durable span state also could not coordinate multiple
application instances in a PostgreSQL deployment.

## Decision

1. **Nonblocking recall sync**: recall enqueues a coalesced per-scope task on a
   bounded background scheduler (`SPAN_INDEX_SYNC_MODE=background` default).
   Tasks are prioritized by durable write version, use a bounded queue and a
   cooperative step budget, and requeue while behind. Query paths use parent
   retrieval as deterministic fallback; explicit status reports readiness,
   lag, outbox/dead-letter, scheduler and rebuild progress. Explicit `sync` mode
   and a bounded `WAIT_TIMEOUT_MS` remain available for read-after-write tests.
2. **Streamed rebuilds with durable cursors**: Qdrant parent documents are read
   via server-side offset pagination; span embeddings/writes are grouped into
   span-count and character-bounded batches. A durable `span_rebuild_jobs` row
   tracks generation, owner/fencing token, cursor and progress. Pause, cancel,
   failure and page-budget stops leave the previous published generation intact;
   resume reuses the same unpublished generation/cursor idempotently.
3. **Published-generation fencing**: every span point carries
   `index_generation` (and schema v2). Rebuild writes a fresh generation;
   retrieval filters by the scope's published generation; publication is a CAS
   transition under an active lease/fencing token followed by best-effort
   cleanup of the old generation. Every external Qdrant mutation revalidates
   lease/fencing and parent liveness/tombstone state immediately before writing.
4. **Distributed coordination**: standalone keeps SQLite. PostgreSQL deployments
   share scope signatures, leases/fencing tokens, checkpoints and generation
   pointers through a lazy additive `span_index_coordination` table in the
   existing metadata PostgreSQL database; SQLite remains the local outbox/job
   cache derived from the shared durable change log.

## Consequences

- Recall never performs full-corpus rebuilds synchronously; derived index
  freshness is explicit and eventually consistent, with deterministic parent
  fallback.
- Rebuild memory is bounded by page size and embed batch budgets; crashes
  between delete/upsert or after upsert before checkpoint commit cannot expose
  partial generations or overwrite a newer published generation.
- Multi-instance PostgreSQL deployments cannot acquire conflicting scope leases
  or publish conflicting generations; a local instance must tolerate stale or
  empty derived state until it re-syncs/rebuilds.
- Phase 38 schema-v1 span points are not mixed with schema-v2 points and must be
  rebuilt; rollback is derived-only (disable span vectors and delete derived
  collection/state files).
