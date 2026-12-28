# Phase 14 lease-fenced scheduled maintenance jobs (2026-12-26)

Scheduled maintenance slice stacked on Phase 13 (`feat/phase13-api-lifecycle-retention`).

## What changed

- `BackgroundTaskManager` adds two durable recurring maintenance job types,
  executed through the Phase 11 lease-fenced/fenced-token worker:
  - `reconcile_mutations`: calls `service.reconcile_pending_mutations(limit)`,
    optionally purges tombstoned orphans via `reconcile_orphan_memories` using
    payload `purge_orphans`, `user_id` and bounded `limit`/`orphan_limit`.
  - `retention_policies`: calls `service.apply_retention_policies(user_id,
    dry_run)` (Phase 13 async delete callback path).
- Recurring schedules registered on start:
  - `maintenance:reconciliation` at `RECONCILIATION_INTERVAL_SECONDS`
    (default 300s), enabled only when the service reports mutation
    coordination enabled (`consistency_status().enabled` fallback to callable
    reconcile method).
  - `maintenance:retention` at `RETENTION_POLICY_INTERVAL_SECONDS` (default
    3600s), enabled when the service exposes `apply_retention_policies`;
    legacy/minimal services skip registration cleanly.
- Config fields (`Config`), API lifespan wiring, background status metadata,
  and `.env.example` updated. Unavailable job types fail cleanly through the
  existing queue retry path rather than silently completing.

## Local verification

- New tests (`tests/test_phase14_scheduled_maintenance.py`): **7 passed** —
  reconciliation + orphan purge payload/result/fencing, retention payload,
  schedule registration intervals, disabled/legacy service skipping, worker
  loop execution of both job types, unavailable job failure path, config env
  overrides and `/v1/background/status` config exposure.
- Targeted suites (`test_jobs_queue.py`, `test_phase11_background_worker.py`,
  `test_public_memory_contract.py`): **20 passed** (**27 combined**).
- Local script (`scripts/verify_phase14_local.py`): **6 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1035 passed, 20 skipped, 58 deselected**
  in 565.28s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Unified service/client live feedback/TMS state refresh, job history
  retention/cleanup and backup coordination, adaptive novelty/utility/confidence
  retention scoring, backup-expiry automation, poisoning/quarantine/trust
  controls, MCP remote auth/scopes, distributed Celery/RQ parity and live
  PostgreSQL migration/backup/outbox/lifecycle validation remain open.
- Providers streaming/circuit-breaker/cost accounting, retrieval optimization
  (FTS5/sparse/adaptive routing), frontend memory-inspection console,
  OTel/Langfuse/correlation/stage metrics, benchmark expansion and
  CI/SBOM/coverage/release gates remain tracked in `docs/GAP_REGISTER.md`.
