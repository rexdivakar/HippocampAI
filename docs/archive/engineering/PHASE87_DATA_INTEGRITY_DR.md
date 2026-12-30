# Phase 87: Data Integrity, Backup Consistency and Disaster Recovery

Status: **IMPLEMENTED / MEASURED / TESTED** on branch `phase87-data-integrity`
(real PostgreSQL + Qdrant failure-injection tests added; legacy pre-Phase-87
count-only backups are rejected fail-closed and must be recreated).

## Implemented protocol

1. **Reliable cross-store consistency protocol** (`deployment/store_backup.py`,
   `vector/qdrant_store.py`): `CONSISTENCY_METHOD =
   verified_cross_store_state_digest_v2` with
   `write_coordination=validated_durable_mutation_sequences`. Point counts are
   no longer the consistency signal.
   - SQLite: `PRAGMA data_version` plus canonical SHA-256 row hashes for every
     table and column row (detects same-timestamp/same-count updates and
     delete+insert swaps).
   - PostgreSQL: SHA-256 digest of every row in every public base table via
     `row_to_json` (covers auth, mutation outbox/batches, tombstones, entity and
     tenant versions, change log, lifecycle and schema migrations); direct
     `backup_postgres_metadata` also fences `pg_dump` with the same full state.
   - Qdrant: `QdrantStore.collection_consistency_state` scrolls every point
     (ids, canonical payloads, vectors) into a deterministic SHA-256 state;
     snapshots are checked before creation, after download, after every stage
     and at backup end.
   - Graph: initial SHA-256 compared with copy, post-stage and final state.
   - Stage boundaries (`after_metadata`, `after_qdrant`, `after_graph`,
     `final_qdrant_states`) are validated so writes between stages fail closed,
     including writes occurring during metadata backup.
2. **Fail closed:** missing/unsupported Qdrant digest methods, unreadable
   SQLite/PostgreSQL state, invalid digest formats, missing manifest consistency
   metadata and legacy count-only manifests raise `BackupError`/`RestoreError`
   and never publish/restore a torn bundle. Failed backups remove partial output.
3. **Explicit force authorization:** `restore_all_stores` and
   `rollback_restore_staging` always require `force=True` (`--force` in CLI);
   `restore_metadata` now also requires force when overwriting existing derived
   lexical/span-state targets; PostgreSQL restore already required force.
4. **Destination-bound restore journal:** journal v2 records a canonical
   `destination_binding` (SHA-256 protected) containing platform/machine,
   database dialect/identity (SQLite paths; PostgreSQL host/port/db/user/database
   OID), metadata/derived/graph target file paths, and Qdrant endpoint plus
   collection names. Resume and rollback recompute/validate binding and fail
   closed on any mismatch.
5. **Resumed-stage and rollback validation:** completed stage actions are
   validated against the backup manifest and live destination state (Qdrant
   state digest/point count, metadata target checksums/integrity, graph checksum,
   purge absence); rollback captures validate every staged file checksum,
   destination path, collection allow-list, SQLite integrity and PostgreSQL
   backup manifest before mutating anything; rollback requires `force=True`.
6. **Post-restore verification:** after Qdrant/metadata/graph stages the restore
   scrubs any restored point referencing restored metadata tombstone IDs
   (`id`, `memory_id`, payload nested references), rescans to prove hard-deleted
   memory did not resurrect, verifies included stale-span points were removed and
   purged derived collections are absent, verifies lexical/span SQLite
   checkpoints/outbox/verifications were invalidated, verifies Qdrant restored
   state digests (unless tombstone scrub intentionally removed points), verifies
   graph checksum, clears Qdrant process caches and clears an optional configured
   cache store/invalidator (failure rolls back the restore).
7. **Real infrastructure failure-injection tests:**
   - `tests/test_phase87_backup_infrastructure.py` (integration): real Qdrant
     same-count payload+vector update and delete+insert swap during snapshot
     download fail closed; real PostgreSQL same-count/same-timestamp row update
     changes the full table digest; real `pg_dump` mutation injection is
     rejected and removes output; a real PostgreSQL + Qdrant restore child
     process is killed (`os._exit(77)`) during metadata restoration after Qdrant
     stages complete, then parent resume validates stages/digests and completes
     restore (verified by database row and Qdrant payload).
   - `tests/test_phase87_backup_consistency.py` (unit, 13 tests): same-count
     Qdrant mutations, writes during metadata/graph stages, fail-closed missing
     digest/corrupt SQLite/PostgreSQL error states, legacy backup rejection,
     force authorization, PostgreSQL backup mutation detection, logical state
     hashing, journal binding mismatch, tampered resumed stage, rollback
     destination/checksum validation, cache invalidation failure rollback,
     tombstoned-memory/stale-span scrub, and same-count post-restore drift.

## Compatibility / migration

- Coordinated backup bundles from Phase 82-86 lack the full state-digest
  consistency metadata and are rejected on restore with a clear fail-closed
  error. Create one new coordinated backup before upgrading restore workflows;
  standalone metadata backup/restore and PostgreSQL utilities remain compatible.
- Existing CLI `backup-all` / `restore-all --force` usage is unchanged; explicit
  rollback now requires `rollback-restore STAGING_DIR --force`.

## Measured validation

- Unit: `pytest tests/test_phase87_backup_consistency.py
  tests/test_phase82_backup_disaster_recovery.py
  tests/test_phase79_production_readiness.py` — 43 passed.
- Extended targeted unit: 126 passed across Phase 38/69/79/81/82/87 suites.
- Local live infrastructure (PostgreSQL 17 local disposable DB + Qdrant 1.20.4
  local disposable server): `tests/test_phase87_backup_infrastructure.py` — 4
  passed; existing `tests/test_postgres_integration.py` — 4 passed.
- No production database/service was used; only disposable local/CI test
  services.
