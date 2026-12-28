# Phase 8 durable mutation coordination, tombstones and reconciliation (2026-12-26)

Stacked on Phase 7 PR #73. Implements the first critical data-consistency slice:
a durable SQLite mutation store/outbox, optimistic entity versions, deletion
tombstones, idempotent REST/SDK-service mutations and reconciliation hooks.

**Consistency model:** metadata/tombstone writes and Qdrant vector mutations are
**not** one atomic cross-database transaction. Tombstones and pending outbox
operations make failures explicit and hide deleted data immediately; pending
operations are replayed idempotently and tombstoned Qdrant leftovers are purged
by orphan reconciliation. This is eventual consistency with durable intent, not
claimed ACID atomicity.

## What changed

### 1. Durable SQLite mutation store and migration `0002`

- New `src/hippocampai/consistency/` package:
  - `MutationStore` with file-backed SQLite WAL tables:
    - `memory_mutations`: pending/completed/failed/compensated operation outbox
      with per-user idempotency keys, request hashes, attempts, bounded errors,
      timestamps and JSON results/payloads.
    - `memory_tombstones`: durable memory deletion/expiry/retention tombstones
      with user, reason, operation link and metadata.
    - `memory_entity_versions`: per-memory version, deleted marker and owner.
  - `MemoryMutationCoordinator` for begin/complete/fail/compensate, pending
    replay, orphan detection/purge and status/listing.
  - Typed errors: `IdempotencyConflictError`, `VersionConflictError`,
    `TombstonedMemoryError`.
- Metadata migrations now include incremental `0002` SQLite/PostgreSQL SQL files
  (`auth/migrations/0002_mutation_coordination.*.sql` + down migrations); the
  PostgreSQL runner now applies post-baseline pending migrations too.
- Config flag `ENABLE_MUTATION_COORDINATION` (default true) and
  `SQLITE_PATH`-backed store for standalone/API/SDK.

### 2. Service and REST API integration

- `MemoryManagementService` accepts `mutation_store` and now:
  - records durable create/update/delete intents before Qdrant mutations and
    completes them afterwards (failure leaves retryable pending outbox entries);
  - supports `idempotency_key` + deterministic request hashes (completed key
    returns stored Memory; same key with different payload raises conflict;
    failed/pending same-hash retries resume the same operation ID);
  - supports `expected_version` optimistic checks for update/delete;
  - writes tombstones **before** deletion, hides tombstoned memories from
    `get_memory`/`get_memories`/recall caches/results, rejects update/delete
    resurrection attempts, and removes stale upserts that race deletion;
  - marks expiration deletes with reason `expired`;
  - exposes pending replay (`reconcile_pending_mutations`) with tombstoned
    create/update compensation, orphan purge (`reconcile_orphan_memories`),
    consistency status, operations and tombstone listing.
- `api/async_app.py`:
  - accepts `Idempotency-Key` on create/update/delete (and legacy compatibility
    route variants), `If-Match`/`X-Expected-Version` on update/delete, returns
    `ETag` with current version, maps idempotency/version conflicts to 409 and
    tombstoned operations to 410;
  - initializes the mutation store in the lifespan and replays pending
    mutations at startup (best effort) with the existing service;
  - mounts admin-only consistency diagnostics/reconciliation routes at
    `/api/consistency/{status,operations,tombstones,reconcile}`.
- New service consistency route module and admin endpoints sanitize operation
  output by omitting mutation payload/snapshot bodies.

### 3. Synchronous/async SDK integration

- `MemoryClient` initializes the same coordinator against `SQLITE_PATH` and:
  - records create/update/delete outbox operations and entity versions for
    `remember`, `update_memory`, `delete_memory`/`forget_memory`, expiration;
  - filters tombstoned IDs from `get_memory`, `get_memories`, and `recall`
    (with bounded extra candidates), and refuses update resurrection;
  - adds `consistency_status`, `list_tombstones`,
    `list_consistency_operations`, `reconcile_pending_mutations` and
    `reconcile_orphan_memories`.
- `AsyncMemoryClient` adds async wrappers for consistency status/replay/orphan
  reconciliation.
- Public exact SDK signatures (`remember`, `recall`, `get_memories`,
  `get_memory`, `update_memory`, `delete_memory`) are preserved.

## Local verification

- New unit tests (`tests/test_phase8_mutation_consistency.py`): **10 passed**
  covering idempotency/duplicates/conflicts, retry/failure/compensation, durable
  tombstones, optimistic versions/conflicts, restart persistence, pending replay
  compensation, orphan detection/purge, REST header/error mappings and admin
  consistency routes.
- Migration/backup tests updated for `0002`: **16 passed** in
  `tests/test_deployment_metadata.py`.
- Local E2E (`scripts/verify_phase8_local.py`, disposable local Qdrant, real
  SDK/service): **29 checks passed** — client create/update/delete versions,
  tombstones, hide/exclude resurrection, orphan purge, failed-delete outbox
  retry, pending-create tombstone compensation, restart persistence, service
  idempotency/conflict/version checks, service tombstone/orphan behavior;
  all run-created collections cleaned.
- Targeted affected suites: **130 passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark"
  --timeout=60 -q`): **987 passed, 20 skipped, 58 deselected** in 573.40s.
- Disposable local Qdrant stopped and storage deleted; temporary mutation DBs
  removed; provided remote Qdrant remained at 0 collections and Redis DB15/DB14
  empty (DB0 untouched).

## Remaining gaps

- Mutation store is SQLite-only today; PostgreSQL SQL migration is added but a
  PostgreSQL-backed outbox/tombstone adapter and live PostgreSQL migration
  validation remain open.
- Reconciliation is exposed manually and on API startup; no scheduled recurring
  background job/lease/fencing worker yet.
- Outbox completed-operation retention/purge policy, tombstone expiry/backup
  coordination, Qdrant snapshot restore-time tombstone enforcement, and
  versioned export/import rollback coordination remain open.
- Client and service still share the coordinator rather than a fully unified
  single application-level memory engine facade; duplicated CRUD flows remain
  to be consolidated without breaking public contracts.
- Feedback/TMS/retention persistence, bounded cache/job leases, adaptive
  retention/scoring, provider completion, frontend/observability and final
  benchmark/CI release tasks remain tracked in `docs/GAP_REGISTER.md`.
