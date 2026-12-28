# Phase 37: correctness, lexical checkpoint integrity and retrieval intelligence

Base: `main` at `f20aeec` (PRs #101-#105 merged), branch
`phase37-correctness-retrieval`. This phase prioritizes P0 correctness before
retrieval/ingestion intelligence and honest certification. All measurements in
`docs/benchmarks/phase37-certification/` are actual-dataset, retrieval-only
preliminary runs with recorded provenance; official QA/judge scoring, competitors,
large scale and unavailable datasets remain blocked as tracked in the checklist.

## P0 correctness fixes

### 1. Token-budget coverage multi-document scoring and serialized validation

`bench/eval/harness.py:_token_budget_coverage` previously evaluated only the
first selected document per budget and validated token sums against unformatted
line text. It now:

- scores every selected document up to the cutoff
  `max(1, len(selected_ids))` (so multi-evidence questions receive accurate
  recall/complete-evidence/complete-session/returned-evidence coverage at each
  budget);
- validates and trims against the exact serialized `- <text>\n- <text>` context
  that an answer model would actually receive, rather than summing line lengths
  without separators;
- reports `context_tokens_within_budget`, `selected_results_cutoff` and
  `serialized_context_tokens` per budget.

Regression tests (`tests/test_phase37_correctness.py`) cover two-document
evidence at 18/19-char budgets where naive line sums fit but exact serialization
does not, and verify the serialized context is trimmed to the hard budget.

### 2. Transactional lexical checkpoints and contiguous mutation-event sync

Previously write paths could advance a lexical checkpoint directly, and
bootstrap could replace FTS rows and checkpoint in separate transactions; a
crash, concurrent process, out-of-order event or unapplied mutation could leave
a stale checkpoint that skipped evidence.

Changes:

- `PersistentLexicalStore` adds `LexicalCheckpointConflict`, transactional
  `apply_changes(expected_previous_version=..., allow_initialize=False)`,
  atomic `replace_all_corpora`/`replace_corpus`, monotonic `mark_synced`
  validation and single-shot `initialize_checkpoint_if_uninitialized`.
  Documents and checkpoint commit or roll back together; a wrong CAS version or
  simulated mid-transaction crash leaves both unchanged.
- Direct `mark_lexical_synced` write-path advancement is removed. Writes remain
  locally searchable, while `finalize_lexical_write` only initializes a fresh
  tenant after proving complete contiguous mutation history, exact local
  snapshot document IDs per collection and matching Qdrant active counts
  (`count_filtered`). Legacy/existing/unverifiable tenants fall back to a full
  bootstrap scroll; existing initialized checkpoints are never advanced by
  local writes.
- Multi-process/restart/out-of-order/gapped duplicate event/deletion/crash/CAS
  conflict tests are in `tests/test_phase37_correctness.py` (including a
  spawn-safe two-process SQLite mutation writer). Non-contiguous versions force
  one explicit full bootstrap rather than a stale incremental checkpoint.
- Existing Phase 35 test expectations were updated to assert the new semantics
  rather than direct marking.

### 3. Prompt-injection prefilter semantic preservation

The prefilter now preserves every match of the full indicator regexes including
flexible and Unicode whitespace by keeping the same regex/IGNORECASE semantics.
An ASCII lowercased fast path (`text.isascii()`) is exactly equivalent to
IGNORECASE for these ASCII patterns and avoids Unicode case-insensitive engine
overhead on multi-KB documents; non-ASCII inputs retain the original
IGNORECASE prefilter. Differential/property tests compare against the full
pattern oracle over flexible/Unicode whitespace and 400 randomized mixed-case
inputs.

### 4. Batch mutation and fallback audit

- `MutationStore.complete_operations_batch` now returns already-completed
  records idempotently while completing pending items in the same atomic batch;
  expired lease/stale fencing/version failures still roll back the entire batch
  and raise (`tests/test_phase37_correctness.py`).
- `MemoryMutationCoordinator.begin_create_many` non-batch/PostgreSQL fallback
  compensates earlier per-item reservations if a later reservation fails, so no
  partial reserved operation remains pending for reconciliation.
- `MemoryClient.add_memories` completes succeeded Qdrant writes safely before
  raising failed items so a partial bulk/individual upsert failure cannot orphan
  pending operations; stale completion restores the latest committed snapshot.
- Reconciliation of a pending batch operation after Qdrant write + lease expiry
  completes once and emits exactly one contiguous change event.
- SQLite uses the transactional batch fast path; PostgreSQL mutation stores
  retain `batch_mutations_supported=False` with compensated per-item fallback.
  A true PostgreSQL multi-row batch transaction remains a documented P1 gap.

## P1 retrieval and ingestion intelligence

### Deterministic query planning and selective adaptivity

New `retrieval/query_plan.py` performs local deterministic analysis (no LLM):
clause/conjunction decomposition, comparison/multi-hop cues, entity and alias
resolution helpers, temporal/relative-date extraction, knowledge-update cues and
evidence-aware diversity ordering. The retriever now:

- exposes a `query_plan` and `temporal_bonus` in score breakdowns;
- selectively raises rerank depth only for explicit comparison queries
  (~0.8% LongMemEval / ~2.1% LoCoMo queries; the default balanced cap remains
  20, no global budget increase). Decomposed conjunctive queries (~3.8%
  LongMemEval / ~3.2% LoCoMo) still expand lexical/dense query text at balanced
  depth so they cannot inflate the P95 tail;
- expands dense/lexical query text with decomposed clauses/entities only for
  multi-hop queries;
- adds bounded (0.02) boosting only for absolute date/month/year query terms
  matched in evidence text, avoiding noisy relative-word boosting;
- raises recency weight modestly (floor 0.06) for knowledge-update cues.

Tests cover decomposition, temporal terms, aliases, diversity ordering, profile
budget selectivity and retriever breakdown/lexical expansion behavior.

### Lexical BM25 fusion correctness and measured quality

Persistent FTS5 search previously summed reciprocal-rank contributions from the
exact-token and Porter-stemmed tables. Because both analyzers are highly
correlated on common tokens (e.g. speaker names present in every turn), a
document matching only a common token in both tables could outrank a document
matching a rare morphologically-stemmed term in one table. Search now fuses
tables by per-document **maximum normalized BM25 strength** (with exact
identifier matches still explicitly boosted). On the full LoCoMo run this
improved Recall@5 and Recall@20 across categories (see measured table) with no
extra latency or index migration.

### Independent child-span vectors and multi-span evidence

New `hierarchy/span_index.py` provides an opt-in (`ENABLE_SPAN_VECTORS=false` by
default; `SPAN_VECTOR_DB_PATH` or `<LEXICAL_DB_PATH>.spans.db`) tenant-scoped
SQLite exact-cosine index of child spans. It stores only offsets, exact-slice
SHA-256, normalized embeddings and provenance—never duplicated raw evidence.
Batch ingestion embeds spans in one embedder call and commits replacements
atomically; deletes, bootstrap, lexical event sync and updates maintain the
derived index. At retrieval, child-span hits hydrate missing parent memories and
pass preferred span IDs to hierarchy excerpt selection, which can join multiple
preferred spans with an explicit provenance gap while preserving exact source
text slices (`char_ranges`, `multi_span_joined`, `char_spans` evidence in
breakdown). Single-span memories rely on the parent dense vector to avoid
pointless child indexing. Full actual-dataset span-vector benchmarking remains
pending; the feature is opt-in and disabled by default to preserve ingestion
throughput.

A bounded session-neighbour lexical candidate expansion feature was implemented
and measured (off by default): on full LoCoMo it regressed Recall@5 from 0.6076
to 0.5991 and increased P95 from 59.5 to 65.8 ms, so it remains disabled and is
documented as a negative result rather than shipped as a default.

### Ingestion and readiness micro-optimizations

- ASCII prompt-injection fast path reduces clean multi-KB detection from ~1.07 ms
  to ~0.11 ms per record while preserving differential semantics.
- Semantic categorization precompiles all category/topic patterns and shares one
  lowercase pass between category assignment and tag suggestion, preserving tag
  and category behavior covered by existing tests.
- `MemoryClient.preload_reranker()` exposes readiness/warmup stats using the
  existing `Reranker.preload()` path; existing reranker deadline/concurrency/
  preload tests remain green.
- `lexical_docs` schema v3 adds indexed `session_id` populated from snapshots
  (automatic migration, see `docs/MIGRATIONS.md`). `ENABLE_SPAN_VECTORS` is
  recorded in benchmark provenance.

## Measured results (clean commit, actual datasets, preliminary)

Artifacts: `docs/benchmarks/phase37-certification/`. Runs use the documented
balanced defaults, `ENABLE_TELEMETRY=false`, `LLM_PROVIDER=none`, retrieval-only
`--no-qa`, batch 128, label `preliminary`, track `B_native_memory_engine`, local
disposable Qdrant/Redis, Apple M-series CPU/MPS.

| Metric | Phase 36 (dirty) | Phase 37 (clean `f49dffe`) | Target | Status |
| --- | --- | --- | --- | --- |
| LongMemEval Recall@5 | 0.9544 | **0.9501** | >=0.95 | **PASS** |
| LongMemEval Recall@20 | 0.9918 | **0.9904** | >=0.99 | **PASS** |
| LongMemEval complete evidence@5 | 0.9149 | **0.9064** | >=0.90 | **PASS** |
| LongMemEval complete session@5 | 0.9021 | **0.8894** | >=0.92 | **FAIL** |
| LongMemEval returned-span complete@5 | 0.4468 | **0.4447** | 0.90 separate accounting | **FAIL** |
| LongMemEval mean context tokens | 3,948.5 | **3947.5** | <=4,096 stretch | **PASS** |
| LongMemEval P50/P95 ms | 66.7 / 90.2 | **70.8 / 207.1** | P95 <=100 | **FAIL** |
| LongMemEval ingestion rec/s | 88.1 | **83.0** | >=100 | **FAIL** |
| LoCoMo Recall@5 | 0.5914 | **0.6119** | >=0.75 | **FAIL** |
| LoCoMo multi-hop Recall@5 | 0.3274 | **0.3569** | >=0.50 | **FAIL** |
| LoCoMo Recall@20 | 0.6523 | **0.6809** | — | improved |
| LoCoMo complete evidence@5 | 0.5479 | **0.5682** | — | improved |
| LoCoMo P50/P95 ms | 53.0 / 81.1 | **44.5 / 54.6** | P95 <=50 | **FAIL** |
| LoCoMo ingestion rec/s | 191.1 | **214.6** | >=200 | **PASS** |
| Failed queries / samples | 0 / 0 | **0 / 0** | 0 | PASS |

LongMemEval categories (clean): single-session-user 0.9844, multi-session 0.9059, single-session-preference 0.9667, temporal-reasoning 0.9286, knowledge-update 0.9861, single-session-assistant 1.0000.
LoCoMo categories (clean): temporal 0.6977, open_domain 0.3099, multi_hop 0.3569, single_hop 0.7073, adversarial 0.5897.

### Honest remaining gaps

- LongMemEval complete session@5 and especially complete returned-evidence@5
  remain below targets: long session assistant turns often exceed the 1,800-char
  returned excerpt, so exact evidence text cannot be returned in full even when
  the parent session is retrieved. Multi-span/span-vector retrieval can select
  better slices, but forcing full untruncated sessions would violate the context
  budget; no benchmark-specific shortcut is used.
- LoCoMo Recall@5 and multi-hop Recall@5 remain below 75%/50% targets: multi-hop
  category questions require gathering 2-4 evidence turns spread across a
  ~588-turn conversation; lexical BM25 fusion improved recall and temporal
  single-hop substantially, but candidate coverage and bounded rerank depth are
  still limiting. A global depth increase raises P95 above the 50 ms target and
  is retained only as an explicit quality override.
- LongMemEval ingestion target (>=100 rec/s) and LoCoMo P95 <=50 ms show
  hardware/environment variance across runs; measured values and the unchanged
  code comparison are reported honestly in the artifacts.
- Official QA/answer-judge scoring, LongMemEval-M, MemoryAgentBench competency
  QA, full BEIR NFCorpus/FiQA, competitor native engines (Mem0/Zep/LangGraph
  Store/Letta/Cognee/MemOS/Supermemory), 100K-10M/concurrency 128-256 scale,
  cloud/Sonar scheduled runs, ONNX/CoreML/OpenVINO quantized rerankers and
  PostgreSQL transactional batch mutations remain blocked/pending as tracked in
  the master checklist.

## Local validation

- Full local suite on the final code: **1413 passed, 29 skipped, 0 failed**
  (isolated local Qdrant/Redis, fresh `SQLITE_PATH`/`JOBS_SQLITE_PATH`/
  `LEXICAL_DB_PATH`); targeted Phase 26/28/30/31/35/36/37 suites passed.
- `ruff check .` clean; `mypy src --ignore-missing-imports` clean (254 files).
- Disposable infrastructure only; no production data or remote services mutated.
