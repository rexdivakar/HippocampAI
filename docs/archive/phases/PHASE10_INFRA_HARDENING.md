# Phase 10 bounded local cache and durable job lease hardening (2026-12-26)

Lightweight-infrastructure hardening on `main` after Phase 9 merge.

## What changed

### 1. Bounded local TTL/LRU cache

- `LocalRedisKVStore` now accepts `max_entries` and `max_bytes` bounds and
  tracks serialized/value byte sizes.
- LRU ordering via `OrderedDict`: reads refresh recency; writes/evictions
  enforce entry and memory limits; oversized entries are skipped safely
  (logged, not cached) and TTL expiry removes both value and accounting state.
- `LocalMemoryKVStore` and `create_memory_kv_store` accept/pass cache limits;
  API lifespan wires `LOCAL_CACHE_MAX_ENTRIES` (default 10,000) and
  `LOCAL_CACHE_MAX_BYTES` (default 32 MiB) config fields.
- Added cache stats (`entries`, `bytes`, limits).

### 2. Durable job leases, heartbeat, fencing and dead-letter handling

- `SQLiteJobQueue` schema adds lease columns (`lease_owner`, `lease_expires_at`,
  `fencing_token`) with automatic `ALTER TABLE` migration for existing job DBs.
- `claim_next(worker_id, lease_seconds)` assigns a lease and increments a
  monotonic fencing token; `heartbeat` extends leases only for matching
  owner/token; `complete`/`fail` accept optional worker/token fencing and reject
  stale workers.
- `recover_expired_leases` requeues only expired/null-lease running jobs;
  legacy `recover_stale_running` behavior preserved for backward compatibility.
- `JobStatus.DEAD_LETTER`, `move_to_dead_letter`, `requeue_dead_letter`,
  `list_dead_letters` provide explicit triage/requeue for failed/exhausted jobs.
- `JobRecord`/`to_dict` expose lease/fencing metadata.

## Local verification

- New unit tests (`tests/test_phase10_infra_hardening.py`): **7 passed**
  covering cache entry/memory bounds/LRU/oversized/TTL/set accounting, factory
  limits and job lease/heartbeat/fencing/stale completion/expired lease
  recovery/dead-letter requeue.
- Existing cache and job queue suites (`test_local_cache.py`,
  `test_jobs_queue.py`): **10 passed** (17 combined).
- Local script (`scripts/verify_phase10_local.py`): **10 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark"
  --timeout=60 -q`): **999 passed, 20 skipped, 58 deselected** in 584.30s.
- `ruff check .` passed; disposable local Qdrant stopped/deleted; temporary
  caches/jobs SQLite files removed; provided remote Qdrant 0 collections,
  Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Background worker integration with lease/fencing parameters and dead-letter
  admin REST/MCP endpoints is not wired yet (`BackgroundTaskManager` still uses
  legacy claim/recover paths).
- Distributed Celery/RQ worker wiring, job backpressure/concurrency limits,
  outbox/lifecycle/job retention backup coordination, live PostgreSQL
  migration/backup validation, adaptive retention/scoring, provider completion,
  frontend/observability, and benchmarks/CI release gates remain tracked in
  `docs/GAP_REGISTER.md`.
