# Phase 82 — Backup consistency and disaster recovery

Status: **IMPLEMENTED / TESTED** for SQLite/graph/Qdrant protocol and staged
restore state machine; PostgreSQL metadata rollback uses the existing
`pg_dump`/`pg_restore` helpers (live PostgreSQL failure-injection remains
deferred to integration infrastructure).

## Implemented

- **Verified logical watermarks during backup**
  - `_StoreWatermarkGuard` captures SQLite `PRAGMA data_version` plus logical
    table counts/timestamps/version sums across auth, jobs, lexical and span
    state databases (or PostgreSQL mutation/lifecycle statistics).
  - Qdrant point counts are checked before/after each snapshot and graph config
    SHA-256 is verified before/after copy.
  - Any concurrent write raises `BackupError` (`logical watermark mismatch` or
    `changed during snapshot`) and removes partial output; manifests publish
    `consistency.method=verified_logical_watermarks`, `quiescent=true`,
    metadata watermark hash, Qdrant point counts and graph digest.
- **Derived span collections**
  - Backup discovers configured `<base>__span_vectors` /
    `SPAN_VECTOR_COLLECTION` collections; snapshots them when present
    (`role=derived_span`) and records `derived_collections` decisions
    (`included_in_backup`, `restore_action`).
  - Restore uploads included derived snapshots or explicitly purges newer live
    stale derived collections (`delete_collection`) when absent from the bundle,
    and invalidates lexical/span checkpoints/outbox/deletion-verification state
    (`derived_span_rebuild_required=true`), preventing stale-memory/span
    resurrection.
- **Staged, resumable, rollback-safe restore**
  - Persistent journal (`restore_journal.json`) with per-stage states
    (`rollback_capture`, `purge_derived:<collection>`, `qdrant:<collection>`,
    `metadata`, `graph`) and atomic writes.
  - Rollback capture stores online SQLite copies (or `pg_dump`), safety Qdrant
    snapshots for every touched collection (including absence markers), and
    graph copy before mutation.
  - Default auto-rollback on any restore-stage failure; `auto_rollback=False`
    keeps staging for `restore_all_stores(..., resume=True)` or
    `rollback_restore_staging(...)` / CLI `rollback-restore`.
  - CLI `restore-all` gained `--staging-dir`, `--no-auto-rollback`, `--resume`;
    new `rollback-restore` subcommand.
- **Failure-injection regressions** (18 tests in
  `tests/test_phase82_backup_disaster_recovery.py`):
  - backup failures at metadata, Qdrant create/download, graph stages, plus
    concurrent metadata write and point-count race clean output;
  - restore failures at rollback capture, derived purge, Qdrant upload (between
    collections), metadata restore and graph restore; all roll back previous
    stages and restore exact live state (points, auth/jobs data, lexical/span
    checkpoints, graph, stale derived collection);
  - resume skips completed Qdrant upload stages; explicit rollback after kept
    failure and after successful restore restores pre-restore live state;
  - CLI `restore-all --staging-dir` and `rollback-restore` roundtrip restores
    live state;
  - backup with no derived span collection followed by restore purges stale
    live `facts__span_vectors` containing a tombstoned memory's span and leaves
    no stale memory/outbox/checkpoint state; backup with derived collection
    includes/restores it.

## Reproduce

```bash
.venv/bin/python -m pytest tests/test_phase82_backup_disaster_recovery.py   tests/test_phase79_production_readiness.py -q
```

## Blockers / notes

- Live PostgreSQL `pg_dump`/`pg_restore` failure injection requires disposable
  PostgreSQL and `pg_dump`/`pg_restore` binaries; SQLite path is fully covered
  locally and PG paths reuse the checksummed metadata helpers.
- Real Qdrant snapshot download/upload operational sizing depends on server
  snapshot storage; local protocol tests use deterministic fake Qdrant
  snapshots and Phase 79 covers authenticated HTTP method encoding.
