# Phase 3 storage and runtime dependency isolation (2026-12-25)

Implements ADR Option A: Qdrant remains authoritative for memory records,
vectors and payloads. SQLite provides standalone auth/accounts/audit/tenant and
durable job metadata; Redis/PostgreSQL/Celery/RQ remain optional distributed
extensions. No ontology or memory-identity semantics were changed.

## What changed

### 1. Dual SQLite/PostgreSQL metadata backend

- Added `src/hippocampai/auth/db.py`: an asyncpg-compatible pool/connection
  adapter over `aiosqlite` with:
  - `$N` parameter binding (including out-of-order/reused placeholders),
    PostgreSQL cast stripping, `NOW()`/`CURRENT_DATE`/`CURRENT_TIMESTAMP`,
    `NOW() +/- INTERVAL`, and `ILIKE` translation;
  - native SQLite `RETURNING`, transaction commit/rollback, serialized
    single-connection access, WAL + foreign keys + busy timeout, and 0600 file
    permissions for newly created DB files;
  - asyncpg-style row records with bool/JSON/date conversion.
- Added `src/hippocampai/auth/schema_sqlite.sql` covering users, API keys,
  usage, organizations, rate-limit buckets, sessions, legacy `audit_log`,
  structured `audit_logs`, retention policies, metadata columns, and
  `user_statistics`/`api_key_statistics` views.
- `create_db_pool(db_type="sqlite"|"postgres")` keeps PostgreSQL as an optional
  backend via asyncpg. `AuthService` and API SQL now pass explicit UUID ids on
  inserts so both backends work identically.
- Config: `DB_TYPE` (default `sqlite`), `SQLITE_PATH` (default
  `data/hippocampai_auth.db`). PostgreSQL schema was extended for structured
  audit tables and `last_login_ip`; existing PostgreSQL deployments without
  `audit_logs` fall back to the in-memory audit logger with a warning.
- `scripts/init_admin.py` bootstraps the admin user on SQLite or PostgreSQL
  (idempotent, supports custom `ADMIN_EMAIL`).
- `async_app` startup initializes `AuthService`/SQLite pool, persisted
  `AuditLogger`/`RetentionManager`, and closes them cleanly on shutdown.
- Mounted admin, usage and audit routers on `async_app` (previously only the
  legacy app mounted admin and usage/audit were unreferenced). Added memory
  CRUD/batch and admin login/logout audit events.

### 2. Redis-optional process-local cache and rate limiter

- Added `src/hippocampai/storage/local_store.py` with
  `LocalMemoryKVStore`/`LocalRedisKVStore` (TTL, JSON serialization, user/tag
  indexes, pipelines, stats) compatible with the async memory KV interface.
- `create_memory_kv_store` honors `CACHE_BACKEND`:
  - `auto` (default): try Redis, fall back to process-local cache on failure;
  - `redis`: require Redis;
  - `local`: never initialize Redis.
- Redis imports became optional so standalone installs do not require the
  `redis` package for the local backend.
- Added `LocalRateLimiter` with the same tier/window API as the Redis limiter;
  `async_app` uses Redis when connected, otherwise the local limiter.
- Cache remains disposable: Qdrant is authoritative for memory records.

### 3. Durable SQLite background jobs

- Added `src/hippocampai/jobs/queue.py` (`SQLiteJobQueue`): persisted job
  records, priority/due ordering, atomic claim, retry with exponential backoff,
  max retries, recurring schedules, cancellation, stale-running recovery and
  queue stats.
- `BackgroundTaskManager` now supports a durable queue: on start it recovers
  interrupted jobs, registers recurring maintenance schedules (expiration,
  optional dedup/consolidation/prospective) and runs a SQLite worker loop.
  `JOBS_BACKEND=memory` retains the legacy in-process loops.
- Added `GET /v1/background/jobs` and durable queue stats under
  `GET /v1/background/status`.
- Config: `JOBS_BACKEND` (default `sqlite`), `JOBS_SQLITE_PATH` (default
  `data/hippocampai_jobs.db`), `JOBS_POLL_SECONDS` (default `1.0`).
- Dependency: `aiosqlite>=0.19,<1.0` added to `saas` and `all` extras;
  `uv.lock` refreshed.
- Deployment defaults updated: compose uses `async_app:socket_app` with a
  persistent data volume and env knobs; Dockerfile default `--workers 1` to
  keep the local SQLite/cache/job owner single-process. Use PostgreSQL + Redis
  + Celery/RQ and explicit worker count for distributed scale-out.

## Verification (local, before push)

- New tests (`tests/test_sqlite_auth.py`, `tests/test_local_cache.py`,
  `tests/test_jobs_queue.py`): **26 passed** (SQL translation/binding, SQLite
  pool/transactions/interval/DATE/views, full AuthService CRUD, AuditLogger
  persistence/retention, admin/usage route queries, local cache/fallback,
  local rate limiter, durable queue retry/recurrence/recovery/persistence,
  BackgroundTaskManager durable worker).
- `scripts/verify_phase3_local.py` against a disposable local Qdrant
  (`http://127.0.0.1:6333`) with **no Redis/PostgreSQL** and SQLite/local
  cache/jobs: **39 end-to-end checks passed**, including admin login/user/key
  APIs, SQLite stats/usage views, memory create/get/recall/update/delete,
  local cache hit, audit persistence/search, durable one-shot job execution by
  the worker, logout, app restart persistence of users/audit/jobs, and cleanup
  of all run-created Qdrant collections and temp SQLite files.
- `scripts/init_admin.py` verified on SQLite (create, idempotent rerun, custom
  email) and `uvicorn hippocampai.api.async_app:socket_app` verified locally
  (startup, `/healthz`, graceful shutdown).
- **Full local unit suite** (`pytest tests/ -m "not integration and not benchmark"`):
  **915 passed, 20 skipped, 58 deselected** in 585.99 s against local
  disposable Qdrant 1.20.4 + provided Redis DB15, including the 26 new Phase 3
  tests and all existing suites.
- Local Qdrant collections and the disposable Qdrant binary were removed after
  validation; provided remote Qdrant remained at 0 collections and Redis
  DB15/DB14 remained empty (DB0 untouched).

## Explicitly still missing / not covered

- **Live PostgreSQL runtime verification** for the Phase 3 additions: schema
  and asyncpg query changes are backward-compatible by construction and CI
  core/Postgres gates run on PR, but no disposable PostgreSQL server was
  available for local E2E.
- **Distributed multi-worker guarantees**: local cache/rate limiter and the
  SQLite job queue are single-process. SQLite queue locking uses busy timeout +
  single owner; there is no cross-process lease/leader election. Distributed
  scale-out still requires PostgreSQL + Redis + Celery/RQ (and explicit
  `--workers` override).
- **Versioned SQLite migrations**: schema is initialized/replayed with
  `CREATE TABLE IF NOT EXISTS` (fresh DBs). There is no Alembic/SQLAlchemy
  migration version table for altering an existing SQLite metadata DB; the old
  branch's SQLAlchemy/Alembic files were not ported.
- **Legacy sync entrypoint** `hippocampai.api.app` now has a Phase 22
  compatibility lifespan bridging cache/auth/metadata initialization; canonical
  runtime remains `async_app`, and compose/Dockerfile target `async_app`.
  Background job processing remains owned by `async_app`.
- **Audit write coverage is partial**: memory CRUD/batch and admin login/logout
  emit audit events; not every admin user/API-key mutation or read path emits
  one yet. Retention policy objects remain in-memory; retention cleanup/report
  queries use persisted `audit_logs`.
- **Generic automation task manager** (`hippocampai.saas.tasks.TaskManager`)
  still uses inline/Celery/RQ backends and in-memory task state; the durable
  SQLite queue currently drives API background maintenance jobs. A generic
  arbitrary job submission API and worker are not exposed yet.
- **Backup/restore and at-rest hardening** for SQLite files (WAL/SHM perms,
  encryption, rotation) are not implemented/tested beyond 0600 DB file mode
  and directory creation mode; live PostgreSQL migration/rollback verification
  remains for Phase 4.
