# Phase 31: Retrieval quality, context efficiency and ingestion throughput

Base: `main` at `3d54d6d` (PRs #98–#99 merged). This document records the
retrieval/quality work addressing the P1 findings from the production review,
including fixed regressions, measured improvements, and remaining gaps.

## Root causes fixed

### 1. Phase 28 rerank-tail regression (LongMemEval ordering collapse)

The Phase 28 tail-preservation loop appended non-reranked candidates with
`rerank_score = 0.0`. `_compute_final_score` maps a zero rerank logit to
`(0 + 10) / 20 = 0.5`, so preserved tail candidates received a synthetic neutral
rerank score and cleanly outranked model-reranked candidates with negative
cross-encoder logits. LongMemEval Recall@5 on the regression subset dropped
from ~0.94 to ~0.54.

**Fix:** preserved tail candidates receive zero rerank contribution and are
sorted in a lower tier after all model-reranked candidates; they are used only
to backfill requested/result slots beyond the reranked set. `tests/test_phase28_correctness.py`
and `tests/test_phase31_retrieval_quality.py` pin this behavior.

### 2. Turn-level memories were session-capped as duplicates

Soft session diversification defaulted to one result per session for every
query. In turn-mode datasets (LoCoMo) all turns share a session ID, so the
second answer turn in the same session was discarded even though duplicate-text
collapse already handled duplicate chunks. Restricting soft diversification to
explicit multi-session comparison queries raised LoCoMo Recall@5 by ~15 points
on the same run/configuration (0.4286 → 0.5813 with rerank/dual channels held
constant), while existing multi-session comparison tests and explicit
`RETRIEVAL_MAX_PER_SESSION` overrides remain strict.

### 3. Single exact-token FTS index missed morphology

`PersistentLexicalStore` now keeps both exact (`unicode61`) and Porter-stemmed
(`porter unicode61`) FTS5 postings over `lexical_docs`, rank-fusing both.
Existing databases self-heal on open by creating/backfilling the stem table
without touching sync checkpoints. Exact identifiers remain exact and
morphological variants (`research`/`researching`) match. The in-memory FTS5
fallback uses Porter.

### 4. Long-memory truncation, context size and reranking

- Reranker long-text truncation now selects the query-relevant overlapping
  window instead of only the leading characters (`Reranker._truncate_for_query`),
  so answer evidence late in a session is visible to the cross-encoder.
- Recall results bound returned long-memory text to a query-relevant excerpt
  (`RETRIEVAL_EXCERPT_MAX_CHARS=1800`, configurable; `0` disables) while
  preserving memory IDs, full payloads in storage, and breakdown provenance
  (`excerpted`, `original_text_chars`).
- Evaluation harness context accounting uses the engine tokenizer when present
  and only falls back to `chars // 4` for adapters without one.
- Hierarchical session-neighborhood boost propagates a bounded score bonus
  from top results to adjacent turns in the same session (radius 2, decay 0.9),
  recorded in `breakdown["neighbor_boost"]`.
- Production config defaults make cross-encoder rerank the primary ranking
  signal when reranking is active (`weight_rerank=0.86`, `weight_sim=0.09`) and
  disable the synthetic-calibration skip by default (gating remains opt-in;
  graph/feedback defaults preserved).

### 5. Ingestion throughput

- Embedding pre-trims text to the effective model window before tokenization
  (`EMBED_MAX_SEQ_LENGTH=128` default; configurable) and uses batch size 128.
- Graph entity/fact extraction is bounded to the first
  `GRAPH_EXTRACTION_MAX_CHARS=1000` characters (configurable).
- Semantic categorization scans a bounded 2,000-char prefix for long documents.
- Identifier extraction uses a linear special-character regex scan (fixed a
  ~6 ms/document Python character-scan hotspot; 6→~0.7 ms/doc).
- Tenant Qdrant filters are built once and cached per store.
- Default search worker count reduced to 1 after profiling showed sequential
  searches avoided HTTP/GIL contention overhead for the two typed collections.

## Validation

Targeted regression suites (all passing before final benchmark rerun):

```bash
pytest tests/test_phase31_retrieval_quality.py tests/test_phase28_correctness.py \
  tests/test_phaseC_lexical_persistence.py tests/test_phaseB_D_profiles_gating.py \
  tests/test_phase29_retrieval_performance.py tests/test_phase30_intelligence.py \
  tests/test_phase20_security_remediation.py tests/test_eval_protocol.py \
  tests/test_eval_gates.py tests/test_eval_metrics.py tests/test_ci_streamlining.py -q
```

`ruff check .`, `mypy src --ignore-missing-imports`, `actionlint`, and
`zizmor --offline .github/workflows` pass. Full local unit suite against
isolated Qdrant/Redis: **1303 passed, 21 skipped, 67 deselected** (plus the
final added filter-cache regression verified in `test_phase31_retrieval_quality.py`:
10 passed). Final full-dataset measurements were executed on the working tree
and are summarized below/above; a clean-commit recertification rerun remains an
explicit follow-up.

## Measured results (actual datasets, working-branch runs)

Reports summarized in `docs/benchmarks/phase31-certification/` (full Markdown +
summary CSV + condensed metrics/provenance JSON; raw per-question JSON remains
in the local run directory, `/private/var/folders/.../p1-runs/`). Both runs used
the repo-default engine configuration at run time (balanced profile,
reranker-primary weights, excerpt cap 1,800, `EMBED_MAX_SEQ_LENGTH=128`,
batch 128, sequential search worker profiling default — later restored to the
existing `RETRIEVAL_SEARCH_WORKERS=2` compatibility default; quality ranking is
unchanged — and actual-tokenizer context accounting) with
`LLM_PROVIDER=none`, retrieval-only `--no-qa`, label `preliminary`, fairness
track `B_native_memory_engine`, and Qdrant v1.20.4 on this machine. They are
not yet clean-commit re-certified/adapted-labeled artifacts; rerun on the final
commit per certification policy.

| Dataset / metric | Phase 26 certified baseline | Phase 31 measured | Target | Status |
| --- | --- | --- | --- | --- |
| LongMemEval-S full Recall@5 | 0.9273 | **0.9374** | ≥ 0.95 | **FAIL (near)** |
| LongMemEval-S full Recall@20 | 0.9908 | **0.9941** | ≥ 0.99 | **PASS** |
| LongMemEval complete session coverage@5 | 0.8681 | **0.8830** | ≥ 0.92 | **FAIL** |
| LongMemEval complete evidence coverage@5 | 0.8830 | **0.8936** | ≥ 0.92 | **FAIL** |
| LongMemEval mean context tokens (actual tokenizer) | 31,142 estimated | **4,042.9** | ≤ 8,000 | **PASS** |
| LongMemEval P50/P95 latency | 202.0 / 264.9 ms | 340.7 / 433.4 ms | P95 ≤ 100 ms | **FAIL (worse: rerank 60 budget)** |
| LongMemEval session ingestion | 32.85 rec/s | **80.98 rec/s** | ≥ 100 rec/s | **FAIL (2.5× baseline)** |
| LoCoMo full Recall@5 | 0.4286 | **0.6848** | ≥ 0.60 | **PASS** |
| LoCoMo multi-hop Recall@5 | 0.2064 | **0.4021** | ≥ 0.40 | **PASS (narrow)** |
| LoCoMo Recall@20 | 0.6035 | **0.7793** | — | improved |
| LoCoMo complete evidence coverage@5 | 0.3898 | **0.6376** | — | improved |
| LoCoMo mean context tokens (actual tokenizer) | 439 (est.) | **522.2** | ≤ 8,000 | **PASS** |
| LoCoMo P50/P95 latency | 56.0 / 70.9 ms | 91.5 / 103.2 ms | P95 ≤ 50 ms | **FAIL (tradeoff for recall)** |
| LoCoMo turn ingestion | 193.1 rec/s | **177.0 rec/s** | ≥ 100 rec/s | **PASS** |
| LongMemEval / LoCoMo failed queries / samples | 0 / 0 | **0 / 0** | 0 | **PASS** |
| BEIR SciFact slice native gate | Recall@5 0.75 / nDCG 0.741 | **0.75 / 0.75** | gate ≥ .5 / .5 | **PASS** |

Observed LongMemEval category recall@5: single-session-user 0.9531,
multi-session 0.9092, single-session-preference 0.9000, temporal-reasoning
0.9060, knowledge-update 0.9931, single-session-assistant 1.0000. LoCoMo:
temporal 0.7612, open_domain 0.3642, multi_hop 0.4021, single_hop 0.7921,
adversarial 0.6682.

### Honest status against P1 targets

| Target | Status |
| --- | --- |
| LoCoMo Recall@5 ≥ 60% | **PASS** (0.6848) |
| LoCoMo multi-hop Recall@5 ≥ 40% | **PASS** (0.4021, narrow) |
| LongMemEval Recall@5 ≥ 95% | **FAIL** (0.9374; gap 1.26 pts) |
| LongMemEval complete session/evidence @5 ≥ 92% | **FAIL** (0.8830 / 0.8936) |
| LongMemEval P95 ≤ 100 ms | **FAIL** (433.4 ms; rerank-heavy CPU path) |
| LoCoMo P95 ≤ 50 ms | **FAIL** (103.2 ms; rerank-heavy CPU path) |
| Average context ≤ 8,000 actual tokens | **PASS** (4,042.9 LongMemEval / 522.2 LoCoMo) |
| Session ingestion ≥ 100 records/s | **FAIL** LongMemEval (80.98; **PASS** LoCoMo 177.0) |
| Zero tenant isolation / retirement / benchmark failures | Regression suites + 0 failed queries/samples retained |

P2/P3/P4 items (credentialed end-to-end QA, MTEB/RULER/ANN/VectorDBBench,
k6/Locust, competitor certification, 100K/1M/10M and >64 concurrency) remain
externally blocked or unmeasured; no synthetic results are substituted.
