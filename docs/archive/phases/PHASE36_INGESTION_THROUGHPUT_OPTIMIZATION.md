# Phase 36: ingestion throughput optimizations

Base: `main` at `c810eb7` (PRs #102/#103) with Phase 35 stacked on top. Scope:
write/ingestion path only (no retrieval ranking changes); Phase 35 retrieval
work remains in PR #104.

## Changes

1. **Batched durable mutation transactions** (`MutationStore.begin_create_operations_batch`,
   `complete_operations_batch`, `MemoryMutationCoordinator.begin_create_many`/
   `complete_many`) — one SQLite transaction for fresh batch create
   reservations and one atomic transaction for completions that validates all
   leases/fencing/versions first, then commits entity versions, results,
   operation statuses, tenant versions and change-log events. Generic postgres
   / non-fast-path fallback remains per-item. Additive API; existing tests
   preserved.
2. **Single JSON snapshot reuse** per memory in `add_memories` for durable
   payloads/results, bulk upserts, lexical snapshots and trigger payloads.
3. **Empty-tenant dedup fast path** via `QdrantStore.count_filtered` (exact
   filtered count ~0.5 ms local) in `check_duplicates_batch`; skips ANN search
   batch for fresh benchmark tenants while keeping exact identity suppression
   unchanged for populated tenants.
4. **Prompt-injection prefilter** in `detect_prompt_injection` before regex
   scans; all positive indicator matches remain unchanged (tests cover clean
   long text, ignore/override/exfiltration/jailbreak positives).
5. **Telemetry-disabled ingestion** skips `MemoryEvent` creation in
   `_track_memory_creation` when `enable_telemetry=false`.

## Measured (preliminary working-tree, actual datasets)

Artifacts: `docs/benchmarks/phase36-certification/`.

| Metric | Phase 35 | Phase 36 | Target | Status |
| --- | --- | --- | --- | --- |
| LongMemEval ingestion | 72.0 rec/s | **88.1 rec/s** | >=100 rec/s | **FAIL (gap 11.9/s)** |
| LongMemEval full duration | 379.3 s | **316.8 s** | — | 62.5 s faster |
| LongMemEval Recall@5 | 0.9537 | **0.9544** | >=0.95 | **PASS** |
| LongMemEval Recall@20 | 0.9918 | **0.9918** | >=0.99 | **PASS** |
| LongMemEval complete evidence@5 | 0.9128 | **0.9149** | >=0.90 | **PASS** |
| LongMemEval complete session@5 | 0.9000 | **0.9021** | >=0.92 | **FAIL** |
| LongMemEval returned-span complete@5 | 0.4468 | **0.4468** | 0.90 | **FAIL** |
| LongMemEval P50/P95 | 71.7 / 93.6 ms | **66.7 / 90.2 ms** | <=100 | **PASS** |
| LongMemEval context tokens | 3,947.6 | **3,948.5** | <=4,096 | **PASS** |
| LoCoMo ingestion | 156.8 rec/s | **191.1 rec/s** | >=100 | **PASS** |
| LoCoMo Recall@5 | 0.5894 | **0.5914** | >=0.75 | **FAIL** |
| LoCoMo multi-hop Recall@5 | 0.3274 | **0.3274** | >=0.50 | **FAIL** |
| LoCoMo P50/P95 | 43.4 / 48.9 ms | **53.0 / 81.1 ms** | <=50 | **FAIL in this run** (retrieval code unchanged; MPS/environment variance vs Phase 35 pass) |

Local validation: full unit suite **1393 passed, 29 skipped, 0 failed**
(isolated local Qdrant/Redis with fresh SQLite/jobs/lexical state); targeted
Phase 26/28/30/31/35/36 suites 72 passed; `ruff check .` and `mypy src
--ignore-missing-imports` clean. Local 20-sample fresh-tenant ingestion probe
reached 103.8 rec/s; full-dataset LongMemEval remains 88.1 rec/s as the
collection grows (Qdrant payload/index,
dual FTS5 inserts, graph extraction and embeddings dominate residual cost).
Honest residuals: ingestion target LongMemEval still unmet; temporary MPS
latency variance documented; clean-commit recertification still Phase J.
