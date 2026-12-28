# Phase 11 lease-fenced background worker and dead-letter admin routes (2026-12-26)

Background-worker hardening on `main` after Phase 10 merge (`7fc1c71`, PR #76).

## What changed

### 1. Lease-fenced `BackgroundTaskManager` worker

- Worker identity defaults to `worker-<hostname>-<pid>-<random>` and is
  configurable via `JOBS_WORKER_ID`; lease duration, heartbeat interval
  (default `lease/3` capped at 30s) and worker concurrency are configurable via
  `JOBS_LEASE_SECONDS`, `JOBS_HEARTBEAT_SECONDS`, `JOBS_MAX_CONCURRENCY`.
- Durable claims pass `worker_id` + `lease_seconds`; completion/failure pass
  the claimed job's `worker_id` + `fencing_token`, so a stale worker whose
  lease was recovered cannot overwrite the new owner's state.
- Long-running jobs execute in a child task while a heartbeat loop extends the
  lease at the configured interval. If a heartbeat reports lost ownership
  (lease recovered by another worker or token changed), execution is cancelled
  and the stale result is discarded without calling `complete`/`fail`.
- Graceful shutdown cancels in-flight jobs and calls `release_lease` (new queue
  method) so the job returns to `pending` with attempts reset immediately
  instead of waiting for lease expiry; fencing token/owner are validated.
- Worker loop enforces `max_concurrent_jobs` as a backpressure bound: at the
  limit it waits for a task to finish before claiming another job. Active job
  IDs and worker config are exposed in background status.
- Startup recovery and API lifespan now use lease-aware
  `recover_expired_leases` instead of blanket `recover_stale_running`, avoiding
  requeueing active leases owned by other workers. Legacy fallback remains if a
  queue implementation lacks lease recovery.

### 2. Dead-letter admin REST endpoints

All admin-only (`require_admin`):

- `GET /v1/background/jobs/dead-letter?limit=100` lists `failed` and
  `dead_letter` jobs.
- `POST /v1/background/jobs/{job_id}/dead-letter?reason=operator` quarantines a
  pending/running/failed job; completed/cancelled jobs return `409`.
- `POST /v1/background/jobs/{job_id}/requeue` requeues a dead-letter job with
  attempts reset; missing/non-dead-letter returns `404`.
- Disabled durable queue returns `503` for mutations and an empty
  `{"durable_jobs": false, "jobs": []}` response for listing.

## Local verification

- New unit tests (`tests/test_phase11_background_worker.py`): **8 passed** —
  fencing-token completion, heartbeat lease extension during a long job,
  lease-loss cancellation without overwrite, max-concurrency backpressure,
  graceful-stop lease release, dead-letter admin move/list/requeue/409/503, and
  HTTP admin authorization (403 for non-admin).
- Targeted existing suites (`test_public_memory_contract.py`,
  `test_jobs_queue.py`, `test_phase10_infra_hardening.py`): **19 passed**
  (**27 combined**).
- Local script (`scripts/verify_phase11_local.py`): **8 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1007 passed, 20 skipped, 58 deselected**
  in 561.58s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; provided
  remote Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- REST/MCP job administration beyond dead-letter list/move/requeue (queue stats
  already exposed), job retention/cleanup and backup coordination remain open.
- Distributed Celery/RQ workers are still separate from the SQLite queue
  lease/fencing worker; live PostgreSQL metadata/migration validation remains
  blocked locally (no Docker/PG engine).
- Scheduled lease-fenced reconciliation/retention jobs, API-service lifecycle
  wiring, adaptive retention/scoring, poisoning/trust controls, provider
  streaming/circuit-breaker/cost accounting, MCP remote auth/scopes, frontend
  console, OTel observability, benchmark expansion and CI/SBOM/coverage/release
  gates remain tracked in `docs/GAP_REGISTER.md`.
