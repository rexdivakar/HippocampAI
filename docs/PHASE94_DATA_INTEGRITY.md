# Phase 94: Data Integrity, Backup Barriers and Deletion Ledger

Status: **IMPLEMENTED / TESTED** for the targeted Phase 87 follow-up gaps
(deletion-ledger resurrection prevention, independent control store,
coordinated backup/restore write barriers and bounded-memory streaming Qdrant
verification). Existing Phase 87 fail-closed/verification guarantees and all
quality/performance thresholds are preserved unchanged.

## Implemented

1. **Independent durable deletion ledger** (`consistency/control_store.py`):
   - Hard deletions are recorded monotonically in a control store separate from
     the metadata database that restore replaces:
     - SQLite: `CONTROL_DB_PATH` or default deterministic
       `<SQLITE_PATH>.control.db` beside the auth DB. Metadata restore replaces
       auth/jobs/derived files but never the control DB file.
     - PostgreSQL: dedicated `hippocampai_control` schema; metadata backup uses
       `pg_dump --exclude-schema=hippocampai_control` and restore only resets
       `public`, so the control schema/ledger persists across restores.
   - `MemoryMutationCoordinator` bootstraps existing metadata tombstones into the
     ledger, checks both stores for tombstone visibility, and mirrors every
     coordinator tombstone/hard-delete into the independent ledger.
   - Backup bundles carry a checksummed `deletion_ledger.json` snapshot
     (`manifest.deletion_ledger`). Restore validates its checksum/format,
     unions backup + current control-ledger entries, syncs restored metadata
     tombstones into the ledger, replays ledger tombstones back into restored
     metadata, and uses ledger+restored tombstone IDs to scrub Qdrant points
     after restore. A backup that predates a hard deletion therefore cannot
     resurrect it, including on a fresh host/control DB.
   - Standalone SQLite `restore_metadata` also reconciles the control ledger
     when a ledger exists (legacy metadata-only backups with no control DB stay
     compatible/no-op).

2. **Coordinated cross-worker write barriers**:
   - `memory_write_barriers` rows (SQLite control DB or PostgreSQL control
     schema) with owner, reason/scope, metadata, timestamps, TTL expiry,
     heartbeat, adoption key and exclusive transaction/PG advisory locking.
   - Backup acquires an exclusive `backup_restore` barrier before watermark
     capture/snapshot and releases in `finally` (including failures).
   - Multi-store restore acquires the barrier before staging/preflight and holds
     it through all stages, rollback and post-restore verification. Resumed
     restore after a crashed process can adopt only an active barrier whose
     `adopt_key` matches the same staging directory; unrelated workers fail
     closed. Expired barriers from crashed processes are ignored/cleaned.
   - Coordinator mutation begin/batch/complete/claim/renew/fail/reconcile/tombstone
     paths and `MemoryClient` `remember`, batch `add_memories`, update, delete
     and user-forget write entrypoints fail with `WriteBarrierError` while a
     barrier is active. Mutations resume after release.

3. **Bounded-memory streaming Qdrant verification**:
   - `QdrantStore.collection_consistency_state` no longer accumulates/sorts
     every full record JSON in memory. It scrolls bounded 256-point pages,
     canonicalizes each record individually, accumulates a 256-bit commutative
     SHA-256 multiset sum + point count, and hashes a small header; order
     independent, bounded page memory, detects payload/vector/count changes.
   - Backup consistency method advanced to
     `verified_cross_store_state_digest_v3` with algorithm
     `sha256_bounded_streaming_commutative_v3`.

## Tests and measured evidence

- `tests/test_phase94_data_integrity.py` (10 unit tests): deletion-ledger
  resurrection prevention after restore; bundle ledger replay on fresh control
  DB; standalone metadata restore ledger replay; barrier blocking/expiry/
  heartbeat/adoption; backup barrier blocking concurrent writer + release on
  failure; restore barrier held during stages + release; existing client
  mutation barrier rejection; streaming digest bounded page size/order
  independence/payload+vector change detection; monotonic ledger/config path.
- `tests/test_phase94_data_integrity_integration.py` (1 integration test, real
  disposable local PostgreSQL 17 + Qdrant 1.20.4): hard deletion recorded via
  real `PostgresMutationStore` after backup, cross-worker subprocess writer
  blocked with `WriteBarrierError` and succeeding after release, restore of
  predating backup keeps independent `hippocampai_control` ledger, re-adds
  tombstone into `public.memory_tombstones`, rolls back post-backup user edit
  and scrubs the deleted Qdrant point.
- Existing real-infrastructure Phase 87 tests re-run locally: 4 passed
  (`tests/test_phase87_backup_infrastructure.py`), including crash-resume
  (`os._exit(77)`) with barrier adoption and same-count Qdrant mutation
  fail-closed. Existing Phase 82/87/26/36 mutation and backup suites remain
  green (targeted unit total 40+ passed in Phase 94 validation).

## Compatibility / migration

- New optional config `CONTROL_DB_PATH` (`docs/CONFIGURATION.md` regenerated).
  SQLite default derives `<SQLITE_PATH>.control.db`; PostgreSQL automatically
  creates/uses `hippocampai_control`. Back up the control DB file/schema with
  the same DR plan as metadata if restoring onto a brand-new host; the backup
  bundle ledger snapshot is also imported automatically.
- New coordinated backup bundles use consistency v3 (streaming Qdrant digest +
  write-barrier/ledger records). Phase 86–87 v2 bundles with old full-memory
  record-list Qdrant digests fail closed and must be recreated before restore
  (same fail-closed migration policy as legacy count-only backups).
- No production database was modified; all integration runs used disposable
  local PostgreSQL/Qdrant test instances and temporary directories.

## Remaining honest gaps / blockers

- Deletion ledger is monotonic tombstone storage (duplicate deletion events for
  one memory are intentionally idempotent, not a full event-sourcing history).
- Distributed multi-host control coordination currently uses the configured
  PostgreSQL schema (shared DB) or shared local control SQLite file; no
  external distributed consensus/object-store ledger is claimed.
- 1M/10M production-scale DR drills and k6/Locust remain blocked as recorded in
  Phase 91/92; no production capacity guarantee is claimed.
