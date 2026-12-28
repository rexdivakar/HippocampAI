# Phase 5 forgetfulness, truth maintenance and selective retention (2026-12-25)

Implements the first verifiable-forgetting/truth-maintenance/retention pass on
the SDK client while preserving existing memory identity and lifecycle APIs.

## What changed

### 1. Verifiable forgetting across derived stores and caches

- `MemoryClient.delete_memory()` and the new `forget_memory()` alias now
  invalidate:
  - Qdrant record and the in-memory BM25/retriever corpus;
  - local KV cache (`kv_store`);
  - live knowledge graph and persisted graph file when present
    (`KnowledgeGraph.remove_memory` removes memory edges and prunes only
    now-orphaned fact/topic/entity nodes, preserving nodes shared with other
    memories, and updates auxiliary indices);
  - TMS belief record, justification text, contradiction links, support links
    and user index (`TruthMaintenanceSystem.forget_memory`);
  - session-derived summary/facts/entities and recomputed memory statistics
    (`SessionManager.invalidate_derived_for_memory`), preventing deleted content
    resurfacing through session summaries;
  - feedback events (`FeedbackManager.remove_memory`);
  - prospective intents linked to the memory (cancelled/detached and source
    context cleared);
  - multi-agent transfer records;
  - stored version snapshots (`MemoryVersionControl.purge_memory`) while keeping
    a content-free `DELETED` audit entry (`forgotten=True`).
- `MemoryClient.expire_memories()` now routes each expired memory through full
  `delete_memory()` cleanup instead of directly deleting from Qdrant.
- `MemoryManagementService.delete_memory()` now also removes the deleted ID
  from the BM25/retriever corpus.
- `RetentionPolicyManager` accepts a full-deletion callback; `MemoryClient`
  wires it to `delete_memory` so retention deletions receive the same cleanup.

### 2. Truth maintenance enforcement during recall

- `TruthMaintenanceSystem` additions:
  - `get_user_beliefs`, `get_inactive_memory_ids`, `update_memory_belief`
    (keeps belief text/confidence in sync after edits and records revision),
    and `forget_memory` (purges belief text and cross-links on deletion).
- `MemoryClient.recall()` excludes memories whose belief state is not `ACTIVE`
  (retracted/suspended/contradicted), fetching additional candidates bounded by
  `top_k_qdrant` so active memories still fill requested top-k. Retracted
  memories remain inspectable by ID for audit.
- Existing bi-temporal retraction/supersession query filtering remains intact.

### 3. Explainable selective retention with protection controls

- `RetentionPolicy` gained deterministic `explain(memory_data)` returning
  decision/reason/age (policy disabled, missing created_at, within retention
  window, pinned/protected metadata or tags, importance/access/confidence/tag
  preserved, eligible), plus optional `min_confidence` and `preserve_pinned`.
- `RetentionPolicyManager.apply_policies()` now:
  - never auto-deletes pinned/protected memories (metadata flags or
    `pinned`/`protected`/`do_not_delete` tags);
  - returns `decisions` with memory ID, policy, decision, reason, age;
  - reports `protected_count` and `failed_count`;
  - uses the full-deletion callback when supplied (dry-run makes no deletions).
- SDK convenience methods added: `create_retention_policy`,
  `list_retention_policies`, `delete_retention_policy`,
  `apply_retention_policies`, `get_retention_statistics`.
- Update versioning fixed: first update records a pre-update snapshot and the
  updated snapshot for rollback; repeated updates append automatically;
  deletion purges snapshots.

## Local verification

- New unit tests (`tests/test_forgetting_and_truth.py`): **7 passed** covering
  TMS inactive filtering/update/forget links, graph orphan pruning/shared-node
  preservation, session derived invalidation, feedback/prospective/version
  cleanup, retention explanations/pinned protection, dry-run decisions,
  callback cleanup and direct-delete fallback.
- Local E2E (`scripts/verify_phase5_local.py`, local Qdrant, real SDK):
  **31 checks passed** — session derived invalidation, persisted graph cleanup,
  TMS retraction top-k filtering and purge on delete/retention, update
  version/TMS sync and rollback, deletion/expiration/retention invalidation of
  feedback/versions/graph/TMS, pinned/protected/recent preservation, dry-run
  decisions, recall non-resurfacing, cleanup of all run-created collections.
- Affected existing regression suites: **126 passed, 4 warnings** (`tests/test_forgetting_and_truth.py`, `test_advanced_features.py`, `test_memory_consistency.py`, `test_comprehensive_validation.py`, `test_tms_integration.py`, `test_truth_maintenance.py`, `test_memory_management_api.py`).
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark" --timeout=60 -q`): **938 passed, 20 skipped, 58 deselected** in 568.18s.
- `ruff check .` passed; changed/new files formatted with `ruff format`.
- Cleanup confirmed local disposable Qdrant collections removed and server/storage deleted; provided remote Qdrant remained at 0 collections and Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- TMS state is still in-memory only; restart persistence to SQLite/PostgreSQL
  and API-service integration are not implemented. `MemoryManagementService`
  does not attach graph/TMS/session/feedback/versioning managers, so API delete
  paths cover Qdrant/cache/BM25/audit but not SDK-derived stores; retention
  policy endpoints are not exposed on REST yet.
- Forgetting covers SDK-owned Qdrant/memory/cache/graph/session/TMS/feedback/
  prospective/version/multi-agent state; Qdrant snapshots, Redis backups, audit
  backups, export files, provenance/telemetry stores and backup expiration
  policies are separate retention surfaces not automatically purged.
- Bi-temporal facts are a separate collection and are not linked to memory IDs;
  deleting a regular memory does not retract matching bi-temporal facts.
- Selective retention is deterministic age/threshold/tag/pinned based; novelty,
  duplication, provenance confidence/future-utility scoring, persisted policies
  and scheduled policy execution are not complete.
- Truth maintenance contradiction reasoning remains heuristic/LLM-assisted, not
  a validated formal truth engine; no quarantine/poisoning workflow yet.
- Broad consolidation provenance/preview/no-hallucination policies and full
  multi-tenant zero-leak regression expansion remain later roadmap phases.
