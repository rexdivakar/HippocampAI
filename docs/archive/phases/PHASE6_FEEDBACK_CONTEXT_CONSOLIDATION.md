# Phase 6 feedback ranking, context provenance and safe consolidation (2026-12-26)

Implements the Phase 6 slice: user-scoped feedback ranking and API ownership,
context-pack score provenance/safe summarization, and evidence-preserving
consolidation with deterministic preview, protection and rollback safety.

## What changed

### 1. User-scoped feedback ranking and API hardening

- `FeedbackManager` scoring/events/aggregated lookups accept an optional
  `user_id` scope; a tenant's feedback can no longer affect another tenant's
  score. Existing unscoped calls remain backward compatible.
- `HybridRetriever` default weights now include the configured feedback weight
  (0.10), passes the memory owner into feedback scoring, and exposes
  `feedback`/`graph` components in the retrieval score breakdown.
- Negative (`outdated`/`not_relevant`) and positive (`relevant`) feedback
  measurably raise/lower final relevance scores and can flip rankings.
- Feedback REST routes now enforce authenticated ownership:
  `POST /v1/memories/{id}/feedback` requires the authenticated user to own the
  memory (and rejects mismatched body `user_id`), while
  `GET /v1/feedback/stats` rejects cross-tenant `user_id` queries.

### 2. Context assembly provenance and safe summarization

- `SelectedItem` carries the retrieval `score_breakdown` (including feedback),
  preserving explainability from retrieval into assembled context packs.
- `ContextPack.metadata` now reports structured `drop_reasons`, `token_budget`,
  and `tokens_remaining` in addition to candidate/selected counts.
- LLM summarization under budget now works whenever an LLM is available (no
  hidden dependency on a separate `summarizer` attribute), rejects empty or
  budget-exceeding output, and preserves the source memory ID, relevance score,
  and retrieval breakdown in the summarized item.

### 3. Evidence-preserving consolidation with preview and protection

- `MemoryConsolidator`:
  - heuristic merge preserves every distinct source fact deterministically
    instead of discarding all but the highest-importance text;
  - LLM prompt forbids invented facts and outputs are checked for lexical
    grounding in source evidence; ungrounded/empty/failed LLM output falls back
    to the deterministic merge;
  - every merged memory records provenance (`consolidated_from`,
    `consolidation_source_memory_ids`, `consolidation_strategy`, `source_count`,
    `evidence_texts`, `consolidated_at`).
- Pinned/protected memories (metadata flags or `pinned`/`protected`/
  `do_not_delete` tags) are excluded from automatic consolidation, with an
  explicit skip reason.
- `MemoryClient.preview_consolidation()` returns deterministic dry-run cluster
  plans, merged previews, token estimates and provenance without writes or LLM
  calls; `consolidate_all_memories(..., dry_run=True, user_id=...)` performs a
  side-effect-free count. Apply mode:
  - stores the merged record and provenance metadata **before** deleting
    originals;
  - rolls back the new record and preserves originals if store/provenance fails;
  - handles dedup reuse of an existing source ID without deleting the surviving
    record;
  - supports optional owner scoping and records provenance via version/audit
    updates.
- `MemoryManagementService.consolidate_memories()` now caches embeddings per
  memory, respects protection, produces deterministic preview groups without
  LLM calls in dry-run, stores merged memories with provenance before deleting
  originals, and reports `proposed_consolidations`, `deleted_originals`,
  `groups` and `skipped` in results.

## Local verification

- New unit tests (`tests/test_phase6_feedback_context_consolidation.py`):
  **13 passed** covering tenant-scoped feedback, retriever feedback ranking and
  breakdown, context breakdown/summarization/drop reporting, evidence-preserving
  heuristic and grounded-LLM consolidation, protection detection, preview/dry-run,
  safe delete ordering, failure rollback, feedback route ownership and service
  preview/protection.
- Local E2E (`scripts/verify_phase6_local.py`, local Qdrant, real SDK):
  **20 checks passed** — feedback score changes per user, tenant isolation,
  breakdown in recall/context, max-items drop reasons/token remaining, LLM
  summary path, consolidation preview/provenance/dry-run, pinned/protected skip,
  safe apply/cleanup, feedback purge on source deletion, merged recall, cleanup
  of all run-created collections.
- Targeted affected suites (`test_phase6_feedback_context_consolidation.py`,
  `test_context_assembly.py`, `test_context_entity_focus.py`,
  `test_scheduler.py`, `test_memory_management_api.py`,
  `test_security_phase1.py`, `test_retrieval.py`,
  `test_advanced_features.py`): **124 passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark"
  --timeout=60 -q`): **951 passed, 20 skipped, 58 deselected** in 546.30s.
- `ruff check .` passed; changed/new files formatted.
- Disposable local Qdrant stopped and storage/temp artifacts removed; provided
  remote Qdrant remained at 0 collections and Redis DB15/DB14 empty (DB0
  untouched).

## Remaining gaps

- Feedback events are still process-memory only; persistence across restart in
  SQLite/PostgreSQL metadata storage and feedback retention policies remain open.
- Consolidation scale/perf tests (large user stores, backpressure), adaptive
  semantic clustering/duplication scoring and episodic-to-semantic promotion
  policies are not complete; protected checks cover pinned/protected flags/tags,
  not full policy-engine/lease coordination.
- Preview is deterministic (no LLM), while apply may use configured LLM;
  a deterministic applied strategy option and persisted consolidation report
  audit beyond memory/version metadata remain future work.
- Context assembly still uses a character-based token heuristic and lacks
  provider tokenizer integration; time-range filters remain post-retrieval.
- FTS5/sparse/adaptive routing, OTel/retrieval-stage metrics, provider/SDK/MCP
  parity, frontend console, and final benchmark/release gates remain open.
