# Production correctness, retrieval hardening and benchmark certification (Phase 28)

Base branch: `main` at `78bb1c0` (PRs #95–#97 merged). Work area:
`src/hippocampai/vector/`, `src/hippocampai/retrieval/`,
`src/hippocampai/jobs/`, `src/hippocampai/tasks.py`,
`src/hippocampai/services/memory_service.py`, `src/hippocampai/client.py`,
`bench/eval/`, `.github/workflows/benchmark-gates.yml`.

This document is the explicit completion checklist and root-cause record for
this pass. It distinguishes **implemented and locally tested**, **partial**,
**blocked externally**, and **not achieved targets**. No new benchmark score is
claimed where the final clean-commit rerun was not executed.

## Root-cause analysis and implemented fixes

### 1. Qdrant distributed write locks and strict mode

**Root cause.** `QdrantStore.write_lock()` lazily created the shared lock
collection without payload indexes on `holder` and `beat`. Strict-mode Qdrant
rejects filtered `set_payload` updates unless filtered fields are indexed
(the cloud validation failure reported `Index required but not found for
"holder"`). Concurrent collection/index initialization was also only guarded by
a process-local boolean without a lock, and old-server version checks happened
only during lock-point creation rather than before entering the lock.

**Implemented.**
- `src/hippocampai/vector/write_lock.py`:
  - `ensure_lock_collection()` idempotently creates the collection and
    `holder` (`KEYWORD`) + `beat` (`INTEGER`) payload indexes, tolerates
    concurrent creators, verifies existing schemas, and retries/raises clearly
    on failure.
  - `validate_server_compatibility()` validates Qdrant server >= 1.16 and is
    enforced before sync/async lock acquisition and lock-point creation.
- `src/hippocampai/vector/qdrant_store.py`: `_locks_init_lock` serializes lazy
  lock-collection initialization per process and uses the idempotent helper.
- Existing atomic filtering/fencing/heartbeat/abandoned-lease takeover behavior
  is preserved.
- Tests (`tests/test_phase28_correctness.py`, `tests/test_write_lock.py`):
  strict filtered payload updates work after index creation; repeated
  initialization is idempotent; old server versions raise `WriteLockError`;
  16 concurrent `write_lock` initializers create one collection/index set;
  existing heartbeat, abandoned lock and competing-writer tests pass.

### 2. Persistent lexical synchronization

**Root cause.** `HybridRetriever._fetch_points_for_lexical()` swallowed
`get_many()` failures and returned only found points. `_sync_persistent_lexical()`
then treated every missing ID as deleted and advanced the SQLite checkpoint,
so a transient Qdrant outage could delete valid lexical entries and mark the
version applied. Event versions were also skipped rather than strictly
validated as contiguous.

**Implemented.**
- `_fetch_points_for_lexical()` returns `(found, all_fetches_succeeded)` and
  records `fetch_failures`; any failed collection fetch aborts the batch
  **without deleting entries or advancing the checkpoint**, allowing retry from
  the same durable `applied_version`.
- `_sync_persistent_lexical()` enforces contiguous mutation versions
  (`applied + 1, +2, ...`), treats duplicate/gapped versions as corruption and
  falls back to the bounded explicit bootstrap snapshot without advancing a
  partial checkpoint.
- `last_lexical_sync` now tracks `fetch_failures` and
  `version_gap_fallbacks`.
- Tests (`tests/test_phaseC_lexical_persistence.py`): transient fetch failure
  preserves existing evidence/checkpoint and retries successfully; duplicated
  or gapped mutation versions trigger bounded fallback bootstrap; existing
  steady-state zero-scroll, delete, update and gap fallback tests still pass.

### 3. Lifecycle job placeholders and coordinated expiration

**Root cause.** `JobScheduler.decay_importance/consolidate_memories` and Celery
maintenance tasks were placeholders. `cleanup_expired_memories` (task) called
raw `qdrant.delete()` bypassing coordinated lifecycle deletion. Expiration
scans in client/service were bounded single-page scrolls (`10000`/`100000`) and
could miss records; protected/pinned metadata was not filtered.

**Implemented (partial).**
- `src/hippocampai/jobs/scheduler.py`: decay and consolidation now call
  canonical `MemoryClient.apply_importance_decay()` and
  `MemoryClient.consolidate_all_memories(dry_run=False)` with error isolation.
- `src/hippocampai/tasks.py`: paginated user enumeration across both typed
  collections; global deduplication/consolidation delegate to canonical
  `MemoryManagementService.deduplicate_user_memories/consolidate_memories`;
  `cleanup_expired_memories` delegates to coordinated
  `service.expire_memories()`; `decay_memory_importance` scans paginated
  collections, skips pinned/protected/legal-hold/archived/expired/quarantined
  records, and updates through `service.update_memory()`.
- `services/memory_service.py` and `client.py` expiration use paginated
  `scroll_all(..., page_size=1000)` and coordinated delete paths, skipping
  protected/pinned records.
- Tests: scheduler calls canonical APIs; cleanup task delegates coordinated
  expiration; existing scheduler/forgetting/consolidation suites pass.
- **Partial:** durable cross-run task checkpoints for interrupted global
  dedup/consolidation/decay jobs are not persisted; 10,000+ record interrupted
  processing and full retention/legal-hold integration load tests are not yet
  demonstrated at scale.

### 4. Retrieval candidate preservation and provenance

**Root cause.** When a bounded cross-encoder reranker returned only its selected
subset, `HybridRetriever.retrieve()` replaced the full fused ordering with the
reranked subset, dropping non-reranked candidates needed to fill `k` after
filtering/diversification. Duplicate-text collapse recorded duplicate IDs but
not their session/provenance sources.

**Implemented.**
- `retriever.py` preserves the complete fused tail when reranking a subset (or
  when a reranker returns fewer items), appending non-reranked candidates with
  their fused score and zero rerank contribution; breakdown includes per-result
  `reranked` plus `duplicate_sources` containing duplicate IDs, session IDs and
  provenance metadata.
- Existing visibility replenishment, duplicate collapse, soft session
  diversity and exact-identifier paths remain intact.
- Test (`tests/test_phase28_correctness.py`): bounded reranker returning 2 of
  many candidates still yields `k=5` with reranked and non-reranked results.
- **Partial/not completed:** hierarchical session→turn→fact indexing,
  query decomposition, temporal/relative-date filtering, entity-aware expansion,
  evidence-aware MMR, actual tokenizer token budgets, calibrated temporal/lexical
  score model, and full top-k guarantee under all visibility/type-cap/session-cap
  combinations remain future work. No performance optimization was accepted
  without matched before/after profiles in this pass.

### 5. Benchmark harness correctness

**Implemented.**
- `bench/eval/run_eval.py`: explicit QA runs (`--no-qa` absent) now **fail with
  exit code 2** when no answer/judge model is configured instead of silently
  falling back to retrieval-only.
- `bench/eval/check_gates.py` + `quality_gates.json`: gates now enforce exact
  `engine`, `ingest_mode`, `dataset_sha256`, `min_samples`, `min_questions`,
  result labels, fairness track, full-scope rejection, failure limits and metric
  thresholds.
- `bench/eval/metrics.py`: added graded-relevance `ndcg_at_k_graded` (`2^rel-1`
  gains) for datasets requiring graded qrels.
- `bench/eval/run_beir.py`: rejects duplicate corpus/query IDs instead of
  silently collapsing many-to-one mappings; missing qrels docs remain recorded
  as `qrels` failures; corpus/queries/qrels checksums embedded in provenance.
- `bench/eval/fixtures/beir_scifact_slice/`: committed 16-doc/4-query actual
  BEIR SciFact slice with upstream provenance for fast native-engine CI smoke.
- Tests cover explicit QA failure, graded nDCG, duplicate rejection and gate
  identity/count/checksum failures.
- **Partial/not completed:** actual model-tokenizer context counts (published
  Phase 26 artifacts still record the char-based estimate), paired baseline
  bootstrap comparison output in the main report, timeout worker quarantine,
  and full expected-count validation on every loader remain open. Published
  Phase 26 full-dataset artifacts were not re-run on this branch, so they are
  not claimed as final clean-commit re-certification.

### 6. CI benchmark gates

**Implemented.**
- `.github/workflows/benchmark-gates.yml` now runs BOTH:
  1. separate pinned full BEIR SciFact controlled BM25 sanity gate; and
  2. actual pinned BEIR SciFact slice evaluated through the native **HippocampAI**
     engine with Qdrant service and pinned embedding model, enforcing a separate
     `beir-scifact-slice-hippocampai` gate.
- Trigger paths cover `bench/eval/**` and retrieval/vector/services/models/client
  changes (still not every PR or unrelated source files).
- **Scheduled/manual workflows restored (PR #99, syntax validated):**
  `nightly-benchmarks.yml` runs full actual LongMemEval-S/LoCoMo/BEIR SciFact
  with pinned dataset/model checksums and uploaded artifacts;
  `qdrant-cloud.yml` runs strict-cloud compatibility + run-scoped cleanup;
  `memory-comparison.yml` runs weekly research comparisons and remains off PRs;
  `sonar_scan.yml` is optional report-only; `large-scale.yml` is manual for
  scale tiers 1K–10M and concurrency 1–256. External cloud/Sonar secrets and
  hosted-runner capacity for 1M/10M remain external blockers, so scheduled
  external execution is not claimed as locally verified.

## Acceptance criteria status (honest, no new full rerun)

| Target | Latest certified Phase 26 value (not rerun on this branch) | Status |
| --- | --- | --- |
| LongMemEval-S Recall@5 ≥ 95% | 0.9273 | **FAIL (below target)** |
| LongMemEval-S Recall@20 ≥ 99% | 0.9908 | **PASS** |
| Complete multi-session coverage@5 ≥ 92% | 0.8681 | **FAIL** |
| Complete evidence coverage@5 ≥ 92% | 0.8830 | **FAIL** |
| LoCoMo Recall@5 ≥ 60% | 0.4286 | **FAIL** |
| LoCoMo multi-hop Recall@5 ≥ 40% | 0.2064 | **FAIL** |
| SciFact nDCG@10 ≥ 0.75 | dense 0.7200 / hybrid 0.7199 / native 0.6458 | **FAIL (below target)** |
| Balanced LongMemEval P95 ≤ 100 ms | 264.9 ms strict cold-per-user | **FAIL** |
| LoCoMo P95 ≤ 50 ms | 70.9 ms (BM25 5.2 ms) | **FAIL native** |
| SciFact P95 ≤ 75 ms | dense 38.5 ms / native 192.6 ms | **PARTIAL** |
| Fast retrieval P95 ≤ 30 ms | not measured this pass | **NOT MEASURED** |
| LongMemEval session ingestion ≥ 100 records/s | 32.85 records/s | **FAIL** |
| Average LongMemEval context ≤ 8,000 actual tokens | 31,142 char-estimated tokens (top-10), actual tokenizer not measured | **FAIL / NOT MEASURED** |
| Zero tenant-isolation violations | existing suites + gate tests pass; no new full audit | **MAINTAINED locally** |
| Zero deleted-memory resurrection | lexical/forgetting suites pass locally; no new full audit | **MAINTAINED locally** |
| Zero silent data loss during mutation recovery | lexical fault-injection tests pass; 10k+ interrupted lifecycle test not run | **PARTIAL** |
| Zero unexpected benchmark failures | CI BEIR actual slice/BM25 gates pass; full runs not rerun | **PARTIAL** |

## Deliverable checklist

1. **Root-cause analysis** — this document plus file/function references above.
2. **Implemented fixes + regression tests** — write-lock strict indexes/compat,
   lexical checkpoint safety, scheduler/tasks canonical lifecycle delegation,
   coordinated paginated expiration, retrieval candidate-tail preservation,
   harness/gate strictness, actual HippocampAI CI slice gate.
3. **Before/after profiles on same hardware** — **not run in this pass**;
   existing basis is Phase 26 artifacts (`docs/benchmarks/phase26-certification`)
   and historical internal Phase A–F profiling. No unmeasured performance
   improvement is claimed.
4. **Actual industry benchmark artifacts** — Phase 26 actual artifacts retained;
   this branch adds an actual BEIR SciFact slice fixture and CI gate, but did
   **not** regenerate full LongMemEval-M, MemoryAgentBench competencies,
   NFCorpus/FiQA, MTEB, RULER, ANN, VectorDBBench, YCSB, k6/Locust, or end-to-end
   answer-generation artifacts.
5. **Competitor comparisons** — existing Mem0/LangGraph/Zep/Graphiti adapters and
   manual comparison workflow remain; Letta, MemOS, Cognee, Supermemory,
   controlled Track A/B/C production adapters and matched real-benchmark
   comparisons are **not implemented** in this pass (external packages/keys
   unavailable locally).
6. **Updated dashboard/README** — Phase 26 dashboard/README remains the latest
   certified artifact; Phase 28 fixes and CI gate are documented in this file,
   `docs/CI.md`, `CHANGELOG.md`, `docs/GAP_REGISTER.md`, `docs/ENGINEERING_PROGRESS.md`.
7. **Trade-off analysis** — document describes latency/coverage/precision gaps,
   candidate-tail preservation trade-off, and operational constraints; no new
   latency Pareto measurements this pass.
8. **ADRs** — `docs/ADR/0003-lock-indexes-lexical-checkpoints-and-lifecycle-canonicalization.md`.
9. **Migration/backward compatibility** — no schema migration; additive runtime
   payload indexes and safe retry semantics; see `docs/MIGRATIONS.md` update.
10. **Explicit completed/partial/failed/blocked checklist** — this document.
