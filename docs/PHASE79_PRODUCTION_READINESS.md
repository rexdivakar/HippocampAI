# Phase 79 — Production reliability and deployment readiness

Date: 2026-12-28. Scope: empty admin UI service, worker healthchecks,
distributed durable-job coordination/recovery/backpressure, backend outage
handling, multi-store backup/recovery, SDK/REST/MCP parity, optional-extra
validation, coverage and large-scale attempts.

Status vocabulary: **IMPLEMENTED/TESTED**, **MEASURED**, **PARTIAL**, **BLOCKED**,
**UNMET**.

## 1. Empty admin UI service resolved

- Removed the legacy `admin` nginx service that mounted the non-existent
  `./admin_ui` directory. The maintained `frontend/` React app (port 81 in
  Compose) already includes operations/lifecycle/observability admin pages.
- Updated `docs/DEPLOYMENT.md`, `docs/SAAS_GUIDE.md`, `scripts/e2e_test.py`,
  `scripts/init_postgres.sh`, `scripts/verify_postgres_docker.sh`.
- Test: `tests/test_phase79_production_readiness.py::test_compose_removes_empty_admin_ui_and_adds_worker_healthchecks`
  (parses Compose YAML and checks no `admin_ui` reference).

## 2. Worker health checks and distributed job coordination

- `celery-worker` Compose healthcheck now runs `celery inspect ping --timeout 5`.
- `celery-beat` writes `--pidfile=/tmp/celerybeat.pid` and healthchecks
  `kill -0 $(cat /tmp/celerybeat.pid)`.
- `BackgroundTaskManager` periodically calls `recover_expired_leases()` while
  polling, so a crashed peer's expired lease is reclaimed without restarting a
  live worker (`JOBS_LEASE_RECOVERY_SECONDS`, default 30s). Status exposes
  `last_lease_recovery_at` / interval.
- Durable queue capacity is bounded by `JOBS_MAX_PENDING` (default 10,000) with
  `QueueBackpressureError`; job-key replacement and recurring upserts remain
  usable when full. Existing lease/fencing/dead-letter/retry logic remains
  unchanged and stale workers cannot complete recovered jobs.
- Tests: `test_bounded_durable_queue_applies_backpressure_and_allows_key_replace`,
  `test_live_worker_periodically_recovers_crashed_worker_expired_leases`,
  plus existing `tests/test_phase11_background_worker.py` and
  `tests/test_phase69_reliability_operations.py`.

## 3. Backend outage handling and bounded queues

Retained and revalidated existing outage semantics: Qdrant search outage falls
back to lexical recall; Redis cache outage continues against Qdrant + durable
metadata with process-local version fallback; PostgreSQL auth fails closed only
when auth is required; span sync scheduler queue is bounded with priority/drop
backpressure; ingestion concurrency is bounded by its semaphore. See
`docs/PHASE69_RELIABILITY.md` and those regression suites. Live multi-service
Compose outage drills remain CI/operator validation (Docker unavailable locally).

## 4. Multi-store backup/recovery

Added coordinated `backup-all` / `restore-all` CLI commands and
`hippocampai.deployment.store_backup` / `QdrantStore.download_snapshot` /
`QdrantStore.upload_snapshot`:

- Bundle directory contains checksummed `metadata/` (SQLite auth/jobs + derived
  lexical/span-state or pg_dump), `qdrant/<collection>/<snapshot>` streamed via
  authenticated Qdrant HTTP API, optional `graph/knowledge_graph.json`, and a
  `manifest.json`.
- Restore pre-validates **all** checksums/integrity/JSON/safe relative paths
  before touching any store; rejects cross-dialect backups; requires force for
  populated metadata; uploads Qdrant snapshots (`priority=snapshot`), verifies
  restored point counts; restores metadata with pre-restore safety copies and
  invalidates derived lexical/span checkpoints/outbox; restores graph with a
  pre-restore copy. Redis is explicitly recorded as excluded disposable cache.
- Tests: `test_multi_store_backup_restore_preflights_checksums_and_invalidates_derived_state`,
  `test_backup_all_and_restore_all_cli_roundtrip`,
  `test_restore_all_rejects_missing_qdrant_store_and_unsafe_graph_path`.
  A manual protocol probe on local Qdrant v1.20.4 confirmed collection snapshot
  create → authenticated download → delete collection → upload restores point
  count; automated tests use deterministic fake Qdrant HTTP protocols for speed
  and corruption injection.

## 5. SDK/REST/MCP parity

- Added MCP `get_memory` tool (ownership-checked, indistinguishable missing /
  foreign errors), bringing core CRUD to six tools:
  `remember`, `recall`, `get_memories`, `get_memory`, `update_memory`,
  `delete_memory`; read-only mode exposes `recall`, `get_memories`, `get_memory`.
- Added `docs/API_PARITY.md` matrix documenting shared core operations and
  interface-specific scope (batch/context/feedback/admin jobs are REST/SDK; MCP
  stdio is single-user without admin identity).
- Tests cover REST core endpoints against a mocked service, real SDK+MCP roundtrip
  on the same in-memory client store, and MCP server tests
  (`tests/test_phase79_production_readiness.py`, `tests/test_mcp_server.py`).

## 6. Installation-extra validation

- Added `scripts/validate_extras.py`: validates unique normalized packages per
  extra, required runtime extras, `all` exact superset of runtime extras, and
  every extra package present in `uv.lock`; optional `--installed` reports which
  import modules are available in the current environment.
- CI lint job runs `python scripts/validate_extras.py`.
- Current validation: **PASS** (empty errors; extras and lock consistent).
  Local `.venv` has saas/api/provider/mcp/parquet/postgres extras importable;
  `rq`/`croniter` absent by design in this minimal env; full `all` extra install
  network install is not claimed.

## 7. Coverage targets

Targets (from earlier gap register): core >90%, overall >85%.

Measured on local full unit suite with coverage (see checklist Phase 80 for
final numbers and exact command). Phase 79 does not weaken targets: actual
coverage is reported honestly in `docs/PHASE71_80_PRODUCTION_CHECKLIST.md`; if
below target it remains **UNMET/unresolved** rather than gated artificially.

## 8. Large-scale attempts

- 1,000 / 10,000 / 100,000-document synthetic tenant-isolated keyword tiers
  **MEASURED** in `docs/benchmarks/phase62-70-certification/scale/phase68_profile.json`
  (100K P50/P95 22.50/26.10 ms cached; peak RSS 708.6 MB; concurrency 1/10/50/100
  zero errors/isolation failures, throughput flat ~252–260 QPS due Python GIL).
- 1,000,000 / 10,000,000 tiers **BLOCKED** locally (host memory/time budget;
  requires dedicated/cluster harness); real HTTP k6/Locust load **BLOCKED**
  (no k6/Locust binary/seeded API service). No estimates reported.

## Validation commands

```bash
.venv/bin/python -m pytest tests/test_phase79_production_readiness.py -q
.venv/bin/python scripts/validate_extras.py --installed
actionlint -color
.venv/bin/zizmor --offline .github/workflows
```
