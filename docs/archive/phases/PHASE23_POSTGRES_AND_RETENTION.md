# Phase 23 — PostgreSQL metadata stores, backups, migration, and retention

Phase 23 closes the remaining metadata/outbox portability and live-PostgreSQL
gaps while keeping SQLite as the standalone default.

## PostgreSQL-backed coordination stores

- `PostgresMutationStore` and `PostgresLifecycleStateStore` implement the same
  outbox/tombstone/version and lifecycle JSON-state contracts as the SQLite
  stores, using `psycopg2` connection pooling and the schema from migrations
  `0002`/`0003`.
- `create_mutation_store(config)` / `create_lifecycle_state_store(config)` select
  SQLite or PostgreSQL by `DB_TYPE`; wired into `api.async_app` and `MemoryClient`.
- Missing PostgreSQL tables fail clearly with instruction to run
  `hippocampai-metadata migrate`.
- `psycopg2-binary` added to the `saas` dependency extra and lockfile.

## Retention automation

- `MutationStore`/`PostgresMutationStore` expose
  `prune_terminal_operations(older_than_days)` and `prune_tombstones(older_than_days)`.
- `MemoryManagementService.prune_consistency_history` and SDK wrapper expose the
  same behavior.
- `BackgroundTaskManager` registers recurring durable job
  `maintenance:prune_consistency` (`prune_consistency`) with config
  `MUTATION_RETENTION_DAYS` (default 30, 0 disables),
  `TOMBSTONE_RETENTION_DAYS` (default 0 = retain indefinitely), and
  `MUTATION_PRUNE_INTERVAL_SECONDS` (default 86400).

## PostgreSQL metadata backup/restore

- `backup_postgres_metadata` runs `pg_dump --format=custom --no-owner
  --no-privileges` with credentials via subprocess environment (never printed),
  writes SHA-256 manifest and manifest metadata, and restricts file modes.
- `restore_postgres_metadata` validates manifest/checksum, requires explicit
  `force=True`, creates a pre-restore safety backup, resets the public schema,
  and restores with `pg_restore`.
- `hippocampai-metadata backup/restore` dispatches by `DB_TYPE`; SQLite behavior
  is unchanged.

## PostgreSQL to standalone SQLite migration

- `hippocampai-metadata migrate-to-sqlite [--sqlite-path PATH] [--dry-run]
  [--overwrite]` copies supported metadata tables in FK order into a temporary
  SQLite database, validates schema head + `PRAGMA integrity_check`, and
  atomically replaces the destination with a `.pre-migration-*` safety copy on
  overwrite.
- Dry-run reports row counts without creating the destination; Redis cache data
  is explicitly disposable and not migrated; Qdrant continues to hold vectors
  and uses snapshot/backup tooling.

## Compose and CI

- Main `docker-compose.yml` and `compose.core.yml` run
  `python -m hippocampai.deployment migrate` before starting uvicorn and wait for
  healthy PostgreSQL/Redis.
- CI integration job adds a disposable `postgres:17-alpine` service and
  `POSTGRES_TEST_*` env for live migration/rollback, outbox/lifecycle store,
  backup/restore, and migrate-to-sqlite tests.
- Documentation: `docs/MIGRATIONS.md`, `docs/BACKUP_RECOVERY.md`, release
  checklist, changelog, gap register.

## Verification

- New live PostgreSQL integration tests: 4 passed against local PostgreSQL
  17.12 (and run in CI with postgres:17-alpine); new unit retention tests: 6 passed.
- Full local unit suite run is recorded in `docs/ENGINEERING_PROGRESS.md`.
- Cleanup verified after manual/integration runs.
