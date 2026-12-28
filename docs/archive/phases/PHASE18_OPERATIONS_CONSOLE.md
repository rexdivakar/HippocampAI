# Phase 18 frontend operations console (2026-12-26)

Frontend operations slice stacked on Phase 17 (`feat/phase17-provider-streaming-fallback`).

## What changed

- Added typed frontend API methods and models for operational diagnostics:
  - `BackgroundStatus`, `BackgroundJob`, `BackgroundJobsResponse`,
    `ConsistencyStatus` types.
  - Background status, job listing/filtering, dead-letter listing, quarantine
    move, dead-letter requeue, consistency status and reconciliation actions.
- Added lazy-loaded `OperationsPage` (`/operations`) wired into the React app
  and management navigation:
  - Summary cards for worker running state/ID, active vs max concurrency,
    pending mutation operations, tombstones/tracked entities.
  - Durable queue status with total/enabled/by-status counters and DB path.
  - Consistency reconciliation action with optional orphan-vector purge,
    pending/completed/failed/compensated status, loading/error/success notices.
  - Filterable background jobs table (type/key, status badge, attempts,
    run time, lease owner/expiry, fencing token, quarantine action and error).
  - Dead-letter triage section with job count, error/reason, updated time and
    requeue action; clear empty/disabled states.
  - Ten-second/15-second polling with manual refresh and React Query
    invalidation after mutations; accessible labels/alerts/status notices.

## Local verification

- `npm run build` (`tsc && vite build`) in `frontend/`: **passed** — TypeScript
  check and Vite production bundle succeeded, including the new
  `OperationsPage` lazy chunk.
- `npm run lint`: **not run successfully** in this environment because the
  script invokes `eslint` but no `eslint` binary is installed (`sh: eslint:
  command not found`); this is recorded as a remaining frontend tooling gap.
- Backend Python code was unchanged in this phase; Phase 17 full local unit
  suite evidence remains **1063 passed, 20 skipped, 58 deselected** on the
  parent branch.
- `ruff check .`, `git diff --check` passed (docs/frontend-only diff).
- No local Qdrant or Redis resources were started for this frontend-only
  verification; prior cleanup state remains remote Qdrant 0 collections,
  Redis DB15/DB14 empty.

## Remaining gaps

- Frontend E2E/accessibility test runner and ESLint dependency installation
  remain missing; UI-only verification is currently `tsc + vite build`.
- OperationsPage relies on admin-protected diagnostics routes; a tailored
  non-admin diagnostics view and richer provider/circuit/telemetry drilldowns
  remain open.
- Broader roadmap gaps: MCP remote auth/scopes, unified service/client live
  lifecycle state, provider fallback telemetry invocation stitching, retrieval
  quality optimization/benchmarks, OTel/Langfuse exporters, adaptive retention/
  scoring, poisoning/trust controls, distributed Celery/RQ and live PostgreSQL
  validation, benchmark/CI/SBOM/coverage/release gates remain tracked in
  `docs/GAP_REGISTER.md`.
