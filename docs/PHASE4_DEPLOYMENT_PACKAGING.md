# Phase 4 deployment profiles, packaging, migration and rollback (2026-12-25)

## Deployment profiles

- `DEPLOYMENT_PROFILE=auto` (default) resolves to `standalone` for SQLite
  metadata and `distributed` for PostgreSQL metadata, preserving existing
  configuration behavior. Explicit profiles are validated at API startup by
  `src/hippocampai/deployment/profiles.py` and fail closed on errors with
  clear warnings for risky combinations.
  - `embedded`: Python SDK/library only; rejected by the HTTP API server.
  - `standalone`: SQLite WAL metadata, Redis-optional local cache fallback,
    SQLite durable maintenance jobs, one API worker; no PostgreSQL/Redis/Celery
    required. Optional Redis acceleration is allowed with a warning.
  - `distributed`: PostgreSQL metadata and shared Redis cache required
    (`CACHE_BACKEND=local` is rejected; `auto` warns about silent fallback);
    SQLite durable jobs are allowed only with a single API worker, otherwise use
    Celery/RQ/external scheduler.
- Compose/staging defaults updated: `compose.core.yml` now explicitly sets
  `DEPLOYMENT_PROFILE=distributed`, `DB_TYPE=postgres`, `CACHE_BACKEND=redis`
  and `/app/data` SQLite job paths (one worker). `docker-compose.yml` defaults
  to distributed PostgreSQL/Redis with worker=1. Standalone override:
  `DEPLOYMENT_PROFILE=standalone DB_TYPE=sqlite CACHE_BACKEND=local`.
- `DEPLOYMENT_PROFILE` added to `.env.example`, README and
  `docs/CONFIGURATION.md`.

## Packaging and dependency metadata

- Core dependencies now declare direct imports `numpy>=1.24,<3.0` and
  `networkx>=3.0,<4.0`.
- Fixed extras drift:
  - `all` now includes `duckdb`, `alembic`, `sqlalchemy[asyncio]`, `mcp`,
    `pyarrow`, `psycopg2-binary`, `rq`, `croniter` (matching SaaS + providers +
    lightweight extras).
  - Added lightweight extras: `parquet` (`pyarrow`), `postgres`
    (`psycopg2-binary`, migrations/consolidation sync path), `rq`, and
    `prospective` (`croniter`).
- Entry points corrected/added:
  - `hippocampai-api` now points to `hippocampai.api.async_app:run_server`
    (the maintained async app, Socket.IO-aware when python-socketio is installed);
  - `hippocampai-metadata = hippocampai.deployment.cli:main`;
  - CLI `hippocampai api` now imports async_app lazily instead of the legacy app.
- `uv.lock` refreshed (296 resolved packages).
- Built wheel/sdist with `uv build`; verified wheel contains
  `deployment/*`, `auth/schema_sqlite.sql`, `auth/schema.sql`, all extras and
  the corrected entry points.

## Metadata migrations and rollback

- Added `src/hippocampai/deployment/metadata.py` with versioned migration
  tracking (`schema_migrations`) and CLI (`python -m hippocampai.deployment` /
  `hippocampai-metadata`):
  - `status`: read-only current/pending/applied/integrity/missing-objects report.
  - `migrate [--dry-run] [--target]`: initializes fresh SQLite metadata from
    `schema_sqlite.sql`, adopts existing complete pre-migrator SQLite DBs
    without data loss by stamping baseline `0001`, refuses partial DBs with a
    safety error, records version/name/applied_at.
  - `rollback [--allow-destructive] [--dry-run]`: destructive downgrade gated
    behind explicit opt-in; drops views/tables in dependency order and removes
    migration rows; supports `base` target.
  - PostgreSQL runner uses asyncpg with the same version table and SQL
    baseline/adoption semantics (not locally exercised against live PG; see
    gaps).
- Not auto-run by the API lifespan. Operators run migrations explicitly after
  backup; SQLite startup still replays idempotent schema for fresh DBs.

## Backup and restore

- `hippocampai-metadata backup --output DIR`: consistent SQLite online backup via
  SQLite's backup API for auth metadata and jobs DB (when present), writes
  `manifest.json` with format version, SHA-256, sizes, schema versions; refuses
  non-empty output directories.
- `hippocampai-metadata restore BACKUP_DIR [--force]`: verifies manifest format,
  safe filenames, SHA-256, and SQLite integrity before touching targets;
  refuses overwriting existing DBs without `--force`; creates timestamped
  `.pre-restore-*` backups when forcing; removes stale `-wal`/`-shm`; verifies
  restored DB integrity.
- PostgreSQL backups are intentionally documented as `pg_dump`/WAL archiving;
  Qdrant memory records remain covered by Qdrant snapshot/backup tooling, not
  this metadata backup.
- `docs/BACKUP_RECOVERY.md` updated with metadata-specific commands and scope.

## Local verification

- New deployment tests (`tests/test_deployment_metadata.py`): **16 passed**
  (profile validation, fresh/adopt/partial DB migration, rollback opt-in,
  backup manifest/checksum/unsafe filename checks, restore force/pre-restore,
  CLI profile/migrate/status/backup/restore and unsafe rollback refusal).
- `scripts/verify_phase4_local.py` against local Qdrant with no Redis/Postgres:
  **23 checks passed**: CLI profile validation/rejections, CLI migrate/status,
  API lifespan profile enforcement, admin login/user, memory create/get/recall,
  durable job execution, audit persistence, CLI backup/refusal/restore with
  pre-restore copies, restored users/audit/jobs visibility via API, adoption of
  pre-migrator copy, destructive rollback on copy, and re-migration.
- `scripts/verify_phase3_local.py` still passes all **39 checks** (backward
  compatibility of SQLite auth/local cache/durable jobs with profile `auto`).
- `uv lock --check` passed (296 packages); wheel/sdist build succeeded and wheel
  metadata/content/entry-point checks passed.
- **Full local unit suite** (`pytest tests/ -m "not integration and not benchmark"`):
  **931 passed, 20 skipped, 58 deselected** in 555.67 s against local
  disposable Qdrant 1.20.4 + provided Redis DB15, including all 16 new Phase 4
  tests and every existing suite.
- **Wheel distribution verification**: `uv build` built wheel + sdist; wheel
  contains deployment/auth SQL modules, `hippocampai-metadata`/`hippocampai-api`
  entry points and all new extras; installed into a clean target with `--no-deps`
  and imported `hippocampai` + `hippocampai.deployment` from the wheel, then ran
  `hippocampai-metadata --json profile` successfully.
- Local Qdrant collections/binary and temporary SQLite files were removed after
  validation; provided remote Qdrant stayed at 0 collections and Redis DB15/DB14
  stayed empty (DB0 untouched).

## Remaining gaps from Phase 4 / ChatGPT analysis

See `docs/GAP_REGISTER.md` for the full register across all 21 review sections.
Phase 4-specific remaining gaps:
- **PostgreSQL live migration/backup verification**: asyncpg migration runner
  is implemented but no disposable PostgreSQL server was available locally;
  `pg_dump`/WAL backup automation is documented, not implemented.
- **Legacy Alembic directory**: the old `alembic.ini`/`alembic/` files remain
  for contributor history and are now explicitly deprecated in
  `alembic/README.md`; `hippocampai-metadata` is the source of truth for schema
  migrations. Live PostgreSQL validation remains an external check.
- **Docker/Compose runtime**: YAML and profile config validated; Docker engine
  was not installed in this environment, so container build/start, Docker
  healthchecks and distributed Compose E2E rely on CI `core-compose`/CI jobs.
- **Packaging extras install matrix**: wheel metadata/content verified; fresh
  env installs of every optional extra (parquet/postgres/rq/prospective and
  framework packages) were not executed locally.
- **Migration runner**: only baseline `0001` exists; future incremental
  migrations use the same registry but none are shipped; JSON/metadata columns
  and views still need careful manual review for any future PG/SQLite dialect
  split.
- **Backup scope**: metadata backup covers SQLite auth/jobs only; Qdrant snapshots,
  Redis cache/session data, graph/knowledge-graph files, and PostgreSQL dumps
  need separate coordinated backup procedures (documented, not automated).
- **Transactional outbox between metadata DB and Qdrant, cross-store crash
  recovery, and orphan detection** remain unimplemented and are tracked in the
  gap register.
