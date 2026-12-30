# Phase 96: Retrieval and Ingestion Performance Optimizations

Status: **IMPLEMENTED / MEASURED / PARTIAL** — exact-cost optimizations landed
on `phase96-retrieval-performance`; unchanged quality and performance targets
remain honestly reported below. LongMemEval P95 <= 100 ms and ingestion >= 200
records/s remain **UNMET** at this phase's final measurement; LoCoMo and
LongMemEval full quality gates are not relaxed. Official QA/competitor/1M-10M
blockers remain unchanged.

## Implemented optimizations

1. **Exact batched token accounting with bounded parallelism and overlap**
   (`bench/eval/harness.py`):
   - `_count_context_tokens_batch` now uses `return_length=True` and parallel
     tokenizer chunks (up to 8 threads; HuggingFace fast tokenizers release the
     GIL) with exact parity to per-text token counts, falling back to the
     original per-text semantics on failure. Small inputs keep the existing
     single-call behavior and configured answer-tokenizer failures remain
     explicit errors.
   - Batch ingestion starts the exact content-token accounting future on a
     dedicated worker concurrently with `add_memories`; both complete before
     `_ingest` returns, so timed ingestion includes the accounting cost while
     avoiding serial wall-clock idle time. A dedicated tokenizer instance is
     resolved for evaluation accounting so concurrent model embedding cannot
     race shared tokenizer state.
2. **Ingestion hot-path CPU reductions**:
   - `SemanticCategorizer.assign_category` gates category patterns against a
     small hint-word set (instead of materializing a set of every unique token
     in a multi-KB transcript) and stops scanning once a category cannot beat
     the current best score or tie an earlier category, preserving the exact
     category selection.
   - `detect_prompt_injection` uses sound necessary literal substring prefilter
     hints (ASCII `lower()`, Unicode `casefold()` for the skip check with the
     original regex prefilter retained before full pattern verification),
     eliminating multi-KB backtracking regex scans for clean transcripts while
     preserving full-pattern findings.
3. **Write-lock initialization/version caching**
   (`vector/write_lock.py`):
   - `ensure_lock_collection` checks existing collection schema and skips
     `create_payload_index` for already-indexed `holder`/`beat` fields;
     concurrent initialization and strict-mode retry semantics are preserved.
   - `validate_server_compatibility` caches the validated server version tuple
     on the client object, avoiding one Qdrant `info()` round-trip per batch
     lock while still rejecting old servers on first contact.
4. **Opt-in fast cross-encoder tokenizer ceiling**
   (`retrieval/rerank.py`, `config.py`, `client.py`, `async_app.py`,
   `tasks.py`):
   - The fast single-label reranker path now honors an explicit
     `fast_max_length`/`RERANK_FAST_MAX_LENGTH` ceiling instead of ignoring the
     configured pair budget.
   - **Default is unset (legacy tokenizer maximum).** A full clean LongMemEval
     ablation with the ceiling forced to 64 measured lower latency but
     regressed required quality gates (see table below), so the change is
     **not enabled by default**; no quality gate/threshold was weakened.
     Explicit opt-in remains available for controlled corpus-specific tests.

## Measurements

### Held-out/dev diagnostic comparison (LongMemEval-S stratified slices)

Stratified 30-sample dev (first 5 per category) and 30-sample holdout (next 5
per category) diagnostic slices from the pinned LongMemEval-S file (adapted
retrieval-only, fresh disposable SQLite state and Qdrant collections, no QA).
These are diagnostic ablations, not official full-dataset certification.

| Slice / run | R@5 | nDCG@10 | Complete evidence@5 | Complete returned evidence@5 | P50 / P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev baseline (before Phase 96) | 0.9350 | 0.9086 | 0.8667 | 0.8333 | 84.8 / 131.5 | 85.3 |
| Dev Phase 96 + fast ceiling 64 | 0.9417 | 0.8867 | 0.9000 | 0.8667 | 77.0 / 116.6 | 114.4 |
| Dev Phase 96 opt-in ceiling 32 (rejected) | 0.8906 | 0.6950 | 0.8000 | 0.7667 | 75.1 / 121.8 | 112.5 |
| Dev Phase 96 opt-in ceiling 48 (rejected) | 0.8528 | 0.7718 | 0.8000 | 0.7667 | 75.7 / 112.7 | 116.1 |
| Holdout baseline (before Phase 96) | 0.9567 | 0.9469 | 0.9333 | 0.9333 | 103.1 / 166.8 | 76.1 |
| Holdout Phase 96 + fast ceiling 64 | 0.9567 | 0.9227 | 0.9333 | 0.9333 | 89.7 / 148.9 | 77.2 |

The holdout slice kept the same R@5/complete-evidence metrics but lost nDCG,
and the full LongMemEval clean run below lost required quality gates; thus the
fast ceiling remains opt-in instead of being enabled globally.

### Full LongMemEval-S clean run (adapted retrieval-only, 500 samples / 500 questions)

Run with `--ingest-mode session --ingest-batch-size 128`, real local Qdrant,
fresh disposable SQLite state/collections, Apple M2 Pro (16 GB), LLM disabled,
span vectors disabled, MPS embedding/reranking.

| Metric | Phase 92 certified baseline | Phase 96 fast-ceiling-64 diagnostic (clean `533b8ac`) | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.9533 | 0.9441 | >= 0.95 (full) / >= 0.97 (eng) | **FAIL / regression; ceiling remains opt-in** |
| Recall@20 | 0.9935 | 0.9935 | >= 0.99 | PASS (unchanged) |
| Complete evidence@5 | 0.9106 | 0.8957 | >= 0.90 | FAIL under ceiling |
| Complete returned evidence@5 | 0.9085 | 0.8936 | >= 0.90 | FAIL under ceiling |
| Complete session@5 | 0.8936 | 0.8830 | >= 0.95 (eng) | FAIL |
| Mean context tokens | 3204.9 | 3211.0 | <= 4096 | PASS |
| P50 / P95 / P99 ms | 87.1 / 153.0 / 197.4 | 75.7 / 131.5 / 186.3 | P95 <= 100 | FAIL (latency improved but target unmet) |
| Ingestion rec/s | 79.6 | 100.2 | >= 200 | FAIL (improved +25.9%) |

Final default-configuration clean run (`a0fb14e`, fast ceiling unset):

| Metric | Phase 92 certified baseline | Phase 96 default clean run (`a0fb14e`) | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.9533 | **0.9533** | >= 0.95 (full) / >= 0.97 (eng) | PASS full target / FAIL engineering target (unchanged) |
| Recall@20 | 0.9935 | **0.9935** | >= 0.99 | PASS |
| nDCG@10 | 0.9284 | 0.9282 | — | essentially unchanged |
| Complete evidence@5 | 0.9106 | **0.9106** | >= 0.90 | PASS |
| Complete returned evidence@5 | 0.9085 | **0.9085** | >= 0.90 | PASS |
| Complete session@5 | 0.8936 | **0.8936** | >= 0.95 (eng) | FAIL (unchanged) |
| Mean context tokens | 3204.9 | 3204.3 | <= 4096 | PASS |
| P50 / P95 / P99 ms | 87.1 / 153.0 / 197.4 | 81.3 / 143.9 / 193.4 | P95 <= 100 | FAIL (tail improved within run-to-run variance; target unmet) |
| Ingestion rec/s | 79.6 | **100.8** | >= 200 | FAIL (improved +26.6%) |
| Failed samples/queries | 0 / 0 | 0 / 0 | 0 | PASS |

Run-to-run variance is disclosed: Phase 92 repeat clean run measured P95 127.2
ms and ingestion 83.0 rec/s, so the default-run latency improvement (~9 ms P95)
is within the observed variability band and is not claimed as a new
statistically stable tail guarantee; the ingestion increase (~21 rec/s) is
above that variability band. No quality gate changed outcome: LongMemEval
full R@5/complete-evidence/returned-evidence gates pass at the unchanged
thresholds while engineering R@5/complete-session/P95/ingestion targets remain
FAIL/UNMET.

### LoCoMo full clean regression run (final code `76e4c1c`, 10 samples / 1,986 questions)

Run with `--ingest-mode turn --ingest-batch-size 128`, fresh disposable state,
no QA, `dirty=False` in provenance. The thread-local read-connection reuse
(`store.py`/`control_store.py`) was added after identifying query-time SQLite
connection-open overhead; the full LME run above was measured before that
timing-only optimization (ranking/quality behavior unchanged and covered by
cross-worker visibility tests). Final LoCoMo run:

| Metric | Phase 92 certified baseline | Phase 96 final clean run (`76e4c1c`) | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.6178 | 0.6120 | >= 0.85 (eng) / >= 0.75 | FAIL (within prior run spread; quality target unmet) |
| Recall@20 | 0.6920 | 0.6882 | — | slightly lower; target unmet |
| nDCG@10 | 0.5632 | 0.5570 | — | slightly lower |
| Multi-hop Recall@5 | 0.3705 | 0.3651 | >= 0.75 / >= 0.50 | FAIL |
| Complete evidence@5 | 0.5743 | 0.5682 | >= 0.80 | FAIL |
| Complete session@5 | 0.7988 | 0.7962 | >= 0.85 | FAIL |
| Mean context tokens | 496.2 | 495.2 | — | stable |
| P50 / P95 / P99 ms | 33.9 / 48.1 / 80.0 | 35.1 / 48.3 / 87.0 | P95 <= 50 | **PASS** (preserved; Phase 88/92 clean runs 48.3/48.1) |
| Ingestion rec/s | 259.6 | 257.2 | >= 250 | **PASS** (preserved; 257.2 vs repeat 262.2) |
| Failed samples/queries | 0 / 0 | 0 / 0 | 0 | PASS |

LoCoMo quality metrics remain **FAIL** against unchanged thresholds (and show
small run-to-run/allocation variance versus Phase 92 baseline; no quality
regression guard threshold was weakened). P95 <= 50 ms and ingestion >= 250
rec/s remain PASS in this clean run. Exact clean full-run reports are copied
under `docs/benchmarks/phase96/`.

### Ablations rejected/blocked

| Option | Measurement | Decision |
| --- | --- | --- |
| `BAAI/bge-base-en-v1.5` (768-dim) | Dev slice R@5 0.6389 vs 0.6427 baseline, multi-hop 0.3830 vs 0.3841, ingestion 130 vs 245 rec/s | Not enabled (no quality gain, 2x ingestion cost) |
| Fast reranker ceiling 32/48/64 | 32/48 regress dev R@5; 64 regresses full LongMemEval required gates above | Opt-in only (`RERANK_FAST_MAX_LENGTH`), default unset |
| ONNX reranker backend | Local `CrossEncoder(..., backend="onnx")` unavailable (`ImportError`), fell back to torch | BLOCKED/unavailable; not claimed |
| Sparse neural/SPLADE and late-interaction models | No matching pinned local model/package in environment; not evaluated | BLOCKED; no fabricated scores |
| Stronger/alternative reranker models | Only cached MiniLM L-2/L-4 (smaller) variants available; not quality-improving vs L-6 and not enabled; larger rerankers require downloads/runtime beyond verified local budget | Not enabled |

## Tests

`tests/test_phase96_retrieval_performance.py` (7 unit tests): fast reranker
path honors an explicit token ceiling while default preserves legacy tokenizer
maximum; parallel batch token accounting exactness and single-call small-batch
parity; fallback to per-text counts; overlapping token accounting with batch
ingestion; lock schema idempotency skip; semantic category fast-path parity
against the reference algorithm; prompt-injection prefilter parity against the
full indicator patterns.

Existing affected suites rerun: Phase 88 latency optimization, Phase 35
retrieval hydration, Phase 28 correctness, Phase 90 ingestion optimization,
Phase 30/31/36/37 intelligence/security/ingestion/retrieval, smart memory, MCP
and config reference docs checks.

## Honest remaining gaps

- LongMemEval P95 <= 100 ms and ingestion >= 200 rec/s remain **UNMET** (clean
  default-configuration numbers in the final table); exact optimizations
  improved measured ingestion but do not close the 2x gap alone.
- LongMemEval/LoCoMo quality targets remain unchanged and unmet per Phase 92;
  no benchmark-specific logic or threshold relaxation was introduced.
- Official QA/judge runs, LongMemEval-M, MemoryAgentBench QA, competitor
  engine runs, sparse/late-interaction model evaluation and 1M/10M tiers remain
  BLOCKED as documented in Phase 92/93; no scores are inferred.
