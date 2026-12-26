# Phase 13 API-service lifecycle wiring and lifecycle REST routes (2026-12-26)

Durable lifecycle wiring stacked on Phase 12 (`feat/phase12-security-limits-redaction`).

## What changed

### 1. Service-level durable lifecycle state (TMS, feedback, retention)

- `MemoryManagementService` accepts a shared `LifecycleStateStore` (API
  lifespan creates it alongside the mutation store when mutation coordination
  is enabled) and wires:
  - `FeedbackManager` into the service and `HybridRetriever` for user-scoped
    feedback ranking.
  - `TruthMaintenanceSystem` with the service conflict resolver and durable
    belief/contradiction state.
  - `RetentionPolicyManager` with the service `delete_memory` callback.
- `create_memory` registers a durable TMS belief; `update_memory` records
  belief revisions; `delete_memory` purges TMS beliefs/links and feedback;
  `recall_memories` and `get_memories` hide tombstoned and non-active belief
  memories while preserving top-k candidate allocation/cache validation.
- `RetentionPolicyManager.apply_policies_async` supports awaiting async delete
  callbacks (service `delete_memory`) and counts failures; synchronous
  `apply_policies` preserves client behavior and rejects async callbacks with a
  clear error instead of silently treating coroutines as truthy.
- Exposed service lifecycle methods for feedback, TMS belief evaluation/
  revision/history/contradictions/resolution and retention policy CRUD/apply/
  stats. Added `TruthMaintenanceSystem.get_contradiction`.

### 2. Lifecycle REST routes

New router `/api/lifecycle` mounted on the async app (authenticated tenant
scope enforced; admin required for global policies/stats):

- Feedback: `POST /feedback/{memory_id}`, `GET /feedback/{memory_id}`,
  `GET /feedback/stats` (ownership/memory checks; 404 for foreign memories).
- TMS: `POST /tms/beliefs/evaluate`, `GET /tms/beliefs/{memory_id}`,
  `POST /tms/beliefs/{belief_id}/revise`, `GET /tms/beliefs/{belief_id}/history`,
  `GET /tms/contradictions`, `POST /tms/contradictions/{link_id}/resolve`
  (belief ownership checks, 404 for foreign/missing beliefs, 400 for invalid
  revisions).
- Retention: `GET/POST /retention/policies`, `GET/PATCH/DELETE
  /retention/policies/{policy_id}`, `POST /retention/apply` (async delete +
  explainable decisions), `GET /retention/stats` (admin). Global policies
  require admin; user-scoped policies enforce owner matches.

## Local verification

- New tests (`tests/test_phase13_service_lifecycle_api.py`): **7 passed** —
  service create/update/delete TMS+feedback wiring, async retention apply
  clearing lifecycle state, restart persistence across service instances,
  async/sync retention callback behavior, route ownership/error mapping for
  feedback/TMS/retention.
- Targeted suites (`test_memory_retention.py`, `test_truth_maintenance.py`,
  `test_phase9_lifecycle_persistence.py`, `test_forgetting_and_truth.py`,
  `test_memory_consistency.py`, `test_public_memory_contract.py`): **71 passed**
  (**78 combined**).
- Local script (`scripts/verify_phase13_local.py`): **9 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1028 passed, 20 skipped, 58 deselected**
  in 646.33s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections (deleted test-run lock collection created by earlier
  targeted runner using `.env` namespace), Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Existing `/v1/memories/{memory_id}/feedback` routes still use the separate
  `MemoryClient` dependency rather than the service feedback manager; a unified
  service/client lifecycle facade or cache refresh/invalidation path is needed
  so both surfaces share live feedback/TMS state without restart.
- Scheduled autonomous reconciliation/retention maintenance jobs using lease
  fencing, adaptive novelty/utility/confidence retention scoring, backup-expiry
  coordination, poisoning/trust controls, MCP remote auth/scopes, distributed
  Celery/RQ and live PostgreSQL validation, provider streaming/circuit-breaker/
  cost accounting, retrieval optimization, frontend console, observability,
  benchmarks and CI/SBOM/coverage/release gates remain tracked in
  `docs/GAP_REGISTER.md`.
