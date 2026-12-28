# Phase 9 persistent lifecycle state for feedback, TMS and retention (2026-12-26)

Stacked on Phase 8 PR #74. Persists SDK lifecycle state in the same SQLite
metadata database used by mutation coordination so feedback, TMS beliefs and
retention policies survive client/API restarts and are included in metadata
backups.

## What changed

### 1. Durable lifecycle state store + migration `0003`

- New `LifecycleStateStore` (`src/hippocampai/consistency/lifecycle_store.py`):
  - `lifecycle_state(namespace, key, user_id, payload, updated_at)` JSON
    document table with per-namespace/user index, WAL and file permissions;
  - `put`/`get`/`list(user_id)`/`delete`/`delete_user`/`stats`; auto-creates
    table for standalone SDK use.
- Metadata migration `0003` SQLite/PostgreSQL SQL files + down migrations added
  to `deployment/metadata.py`; runner applies them after `0001`/`0002`.
- `MemoryClient` initializes the lifecycle store alongside the mutation store
  (same `SQLITE_PATH`) and injects it into lifecycle managers.

### 2. Persistent FeedbackManager

- Optional `state_store` loads persisted feedback events on construction;
  `record_feedback` persists events; `remove_memory`/delete removes persisted
  feedback; user-scoped scoring remains intact after restart.
- Unix-scoped/legacy constructors continue working in memory.

### 3. Persistent TruthMaintenanceSystem

- Optional `state_store` hydrates beliefs, memory/user indexes and contradiction
  links on construction.
- Mutations persist state: `evaluate_belief`, contradiction detection,
  confidence propagation, `revise_belief`, contradiction resolution,
  `update_memory_belief`, and `forget_memory` (durably deletes forgotten belief
  and related links so deleted content/memory cannot resurface after restart).
- Retraction/exclusion behavior remains intact across client restart.

### 4. Persistent RetentionPolicyManager

- Optional `state_store` hydrates policies/user index on construction.
- `create_policy`, `update_policy`, `delete_policy` and applied policy stats
  (`deleted_count`, `last_run_at`) are persisted; dry-run still makes no writes.
- Existing in-memory manager API remains backward compatible.

## Local verification

- New unit tests (`tests/test_phase9_lifecycle_persistence.py`): **5 passed**
  covering JSON store CRUD/restart, feedback persistence/removal, retention
  policy create/update/apply/delete persistence, TMS belief/revision/update/
  forget persistence and legacy in-memory compatibility.
- Updated metadata migration/backup tests and existing TMS/forgetting suites:
  **43 passed**.
- Local E2E (`scripts/verify_phase9_local.py`, disposable local Qdrant, real
  SDK): **8 checks passed** — persisted feedback/TMS/retention state, refreshed
  client restart recovery of feedback score/TMS retraction/revisions/recall
  exclusion/retention policy, durable delete of policy, and deletion purging
  persisted TMS + feedback state; run-created collections cleaned.
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark"
  --timeout=60 -q`): **992 passed, 20 skipped, 58 deselected** in 610.45s.
- Disposable local Qdrant stopped and storage deleted; temporary lifecycle DBs
  removed; provided remote Qdrant remained at 0 collections and Redis DB15/DB14
  empty (DB0 untouched).

## Remaining gaps

- API service still lacks full TMS/session/feedback/versioning manager wiring;
  lifecycle state is persisted through the SDK/lazy API client and moving all
  managers behind the shared service/engine facade remains open.
- Retention policies are not yet exposed as REST endpoints or scheduled
  autonomous jobs (destructive retention remains opt-in/manual).
- Bounded local TTL/LRU cache limits, durable job leases/heartbeat/fencing/
  dead-letter worker hardening, outbox/tombstone retention/backup coordination,
  PostgreSQL live migration/backup validation, adaptive retention scoring,
  evidence-preserving consolidation at scale, provider completion, frontend/
  observability, and comprehensive benchmarks/CI release gates remain open.
