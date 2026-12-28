# Phase 21 — Pending gap closure: forgetting, API contracts, retrieval concurrency and frontend gates

Phase 21 targets actionable gaps remaining after Phase 20 while preserving the
public SDK/API contracts, tenant ownership checks, and the SQLite-first
deployment model.

## Verifiable forgetting and retention

- **Telemetry**: `MemoryTelemetry.forget_memory(memory_id)` now recursively
  removes or scrubs nested trace metadata, events, results and LLM invocation
  metadata/attempt errors; `forget_user(user_id)` removes attributed traces and
  invocations. Client deletion records its delete-duration metric, then scrubs
  the deleted memory's telemetry.
- **Qdrant snapshots**: `QdrantStore.list_snapshots`/`delete_snapshot`,
  `MemoryClient.purge_snapshots`, and admin-only
  `POST /api/consistency/snapshots/purge` cover collection snapshots (which are
  not tenant-scoped and can resurrect forgotten content).
  `MemoryClient.forget_memory` purges snapshots by default and supports
  `purge_snapshots=False` when an external backup system manages them.
- **Bi-temporal and provenance**: deleting a memory removes linked bi-temporal
  fact versions and scrubs forgotten parent/ancestor/child/citation/transformation
  references from remaining memories' lineage metadata in both client and
  service delete paths.
- **Audit and exports**: `AuditLogger.forget_resource` redacts free-form
  descriptions/old/new/metadata while keeping content-free audit evidence; API
  delete paths invoke it before writing the deletion event.
  `MemoryExporter.forget_from_export` atomically removes matching records from
  JSON/JSONL/CSV/Parquet exports (including gzip JSON/JSONL/CSV).
- **Backup retention**: `cleanup_metadata_backups` and the
  `hippocampai-metadata cleanup-backups ...` CLI prune expired/excess SQLite
  metadata backups by manifest `created_at`, skipping symlinks and unrelated
  paths, with dry-run support.
- **Import failure handling**: `ImportOptions.rollback_on_error` best-effort
  deletes records created/replaced before a failure, reports rollback failures,
  and keeps counters accurate; Parquet import reads pyarrow rows without pandas.

## API contracts and route ownership

- Added a backward-compatible error envelope at the async API boundary:
  `detail` remains exactly where FastAPI clients expect it, plus `error`,
  `message`, and `request_id`; validation errors are JSON-safe encoded.
- Added offsets to memory query/service/client/backend/async paths, sessions,
  background jobs/dead-letter, monitoring events, consistency operations and
  tombstones, consolidation runs, compaction history, and dashboard recent
  activity. Existing list response shapes are preserved where tests treat them
  as exact contracts.
- Corrected the read-only POST scope allowlist so `/v1/healing/full-check`
  requires write scope (it can mutate when `dry_run=false`).
- Legacy healing/prediction routes now declare tenant-ownership dependencies
  and collaboration route access requires admin in authenticated mode;
  `require_query_user` checks path-scoped `user_id` as well as query params.

## Retrieval and performance

- Added bounded cross-collection search concurrency via
  `HybridRetriever(search_workers=...)` / `RETRIEVAL_SEARCH_WORKERS`
  (default `2`, max `8`), preserving ordered fusion and shared cache locks.
- Wired the setting through client, service, API lifespan, and Celery task
  service construction; `.env.example` documents it.

## Frontend

- Added ESLint 10 flat config + dependencies and repaired all blocking lint
  issues in the existing frontend pages/hooks.
- Added Vitest + jsdom + Testing Library + axe-core tests for `LoginPage`,
  `Layout`, and in-memory auth-token handling, plus accessible labels/landmarks
  and mobile menu/dropdown state attributes.
- Added Playwright Chromium E2E smoke tests for the browser login flow,
  validation feedback, no token persistence in localStorage, and dashboard shell.
- CI's `frontend-build` job now blocks on `npm ci`, `npm run lint`, `npm test`,
  `npm run build`, and Playwright E2E before the existing Docker/audit builds.

## Verification

- `tests/test_phase21_pending_gaps.py`: 19 tests (18 pass, 1 optional Parquet
  test skipped when PyArrow is unavailable).
- Full local unit suite with disposable local Qdrant 1.20.4 and local Redis
  DB15 (`pytest tests/ -m "not integration and not benchmark" -q --timeout=60`):
  **1130 passed, 21 skipped, 58 deselected in 493.62s (8:13)**.
- Public SDK contract guard (`tests/test_public_memory_contract.py`): 6 passed;
  original `MemoryClient.get_memories` signature preserved, offset support
  added through `get_memories_paginated` / `get_memories_paginated_async`.
- `ruff check .` and `mypy src --ignore-missing-imports` (237 source files)
  passed; `actionlint .github/workflows/ci.yml` passed.
- Frontend: ESLint (`--max-warnings 0`) passed; Vitest 2 files / 6 tests passed
  (including axe accessibility checks); `npm run build` passed; Playwright
  Chromium E2E 2 tests passed; `npm audit --audit-level=high` found 0
  vulnerabilities; `npm ci --dry-run` lockfile check passed.
- Cleanup verified: disposable local Qdrant/Redis stopped and deleted; local
  ports closed; remote Qdrant collections 0; remote Redis DB15/DB14 size 0
  (DB0 untouched).

## Remaining external or broader gaps

- Live Docker Compose and PostgreSQL migration/backup/outbox/lifecycle
  validation require a disposable Docker/PostgreSQL environment.
- Distributed Celery/RQ worker lease parity and full MCP job-admin parity.
- FTS5/sparse retrieval evaluation, adaptive top-K, and matched retrieval
  quality/backpressure benchmarks.
- Live provider streaming/endpoint validation; licensed LongMemEval/LoCoMo/
  MemoryAgentBench datasets; Letta/Cognee/Zep Cloud comparison runs (Zep Cloud
  needs repository secret `ZEP_API_KEY`).
- Legacy `api.app` lifespan bridge and Alembic deprecation were subsequently
  completed in Phase 22; coverage thresholds and final approved release notes
  remain open.
