# Performance engineering

HippocampAI's goal is memory quality and practical retrieval latency, not
winning a selectively configured microbenchmark. Public benchmark evidence is
restricted to actual benchmark datasets with recorded provenance; synthetic
fixtures are internal engineering tests and are not published as benchmarks.

## Current public evaluation (industry-standard datasets)

The current published certification is
[`docs/PHASE26_BENCHMARK_CERTIFICATION.md`](archive/phases/PHASE26_BENCHMARK_CERTIFICATION.md)
with machine-generated artifacts and dashboard under
[`docs/benchmarks/phase26-certification/`](benchmarks/phase26-certification/):

- **LongMemEval-S cleaned, full 500 questions** — HippocampAI Track B
  (session-mode adaptation, retrieval-only): Recall@5 **0.9273**, Recall@20
  **0.9908**, complete session coverage **0.8681 @5 / 0.9766 @20**, P50/P95
  **202.0/264.9 ms**, zero failures. Matched Track A BM25 session-mode:
  Recall@5 0.9180, Recall@20 0.9809. Target status: Recall@5 and Recall@20
  pass; complete multi-session coverage misses 90% at @5 and passes at @20.
- **LoCoMo, all 10 conversations / 1,986 QA** — HippocampAI Track B
  retrieval-only: Recall@5 0.4286, Recall@20 0.6035, complete session coverage
  0.8120/0.9199, P50/P95 **56.0/70.9 ms**, batch ingestion 200.2 records/s;
  Track A BM25 baseline Recall@5 0.4853, Recall@20 0.6358. Official LoCoMo
  end-to-end F1/accuracy is not measured without an answer LLM.
- **BEIR SciFact, 5,183 docs / 300 queries** — Track A controlled baselines:
  dense Qdrant nDCG@10 0.720, hybrid nDCG@10 0.720 / Recall@5 0.796, BM25
  nDCG@10 0.664; Track B native HippocampAI nDCG@10 0.646 / Recall@5 0.739.

These are adapted retrieval-only protocols (not official leaderboards) on CPU
(Apple M2 Pro, 10 cores, 16 GB RAM, local disposable Qdrant, `LLM_PROVIDER=none`,
`BAAI/bge-small-en-v1.5`, balanced profile). Tracks A/B and ingestion
adaptations are kept on separate dashboard boards; per-category metrics,
bootstrap CIs, raw measurements and failure accounting are in the artifacts.

### Honest limits and unmet performance targets

- Fast/deep/research full-dataset profile matrices were not run; balanced
  strict first-query-per-user P95 is 264.9 ms on LongMemEval (FAIL ≤100 ms) but
  70.9 ms on LoCoMo (PASS). Repeated same-user steady-state queries measured
  24–25 ms after warm-up. See certification doc for details.
- LongMemEval complete evidence/session coverage misses 90% at cutoff 5
  (0.8830/0.8681) and passes at cutoff 20 (0.9830/0.9766).
- End-to-end QA/abstention (Track C), MemoryAgentBench competencies, RULER,
  MTEB, VectorDBBench, ANN-Benchmarks, SWE-bench Verified, k6/Locust and
  competitor native engines are blocked by unavailable external
  packages/datasets/credentials; honest BLOCKED artifacts are committed under
  `docs/benchmarks/phase26-certification/optional_suite_status/`. No synthetic
  score is substituted.
- Batch ingestion ≥5× baseline, ≥70% fewer cross-encoder updates, ≥50% fewer
  DB calls/write, ≥50% context-token reduction, 100K/1M/10M scale and
  concurrency 128/256 are not demonstrated on actual benchmark datasets.

## Historical internal Phase A–F profiling (not published benchmarks)

[`docs/PHASE_A_F_EVIDENCE.md`](archive/phases/PHASE_A_F_EVIDENCE.md) contains prior-PR internal
engineering profiling (smoke/synthetic/held-out fixtures, small subset and
before/after latency experiments, cProfile/flamegraph and model-backend
fallback artifacts). Those rows are retained as internal regression/engineering
history and must not be cited as industry benchmark results. Synthetic
publication workflows for `benchmark-results` / `comparison-results` have been
retired; current CI gates use the actual BEIR SciFact benchmark
(`.github/workflows/benchmark-gates.yml`).

## Profiling and the optional Rust experiment

On pull requests and manual smoke runs, a separate internal CI job with fresh
local Qdrant and Redis containers can profile the adapter and record cProfile
`.prof`/`.txt` outputs plus independent native-RRF algorithm comparison
(`bench/native_rrf.rs`). Rust is not in the SDK or wheels; the prototype is
never invoked by the application and is not claimed as an engine speedup.

## Promotion criteria for engine changes

1. Fix missing/lost evidence before changing ranking: exact identity, user
   isolation, time/version constraints, tombstones and retention are invariants.
2. Use category and per-question diagnostics; inspect routing, candidate recall,
   reranking and thresholds without tuning on held-out evaluation questions.
3. Profile production-like workloads. Optimize Qdrant round trips, embedding
   batching/caching, and ranking candidates only where measured.
4. Compare main and candidate on matched hardware, model, input and storage;
   warm and cold runs, realistic corpus scales, concurrency, repeated seeds.
   Report distributions, not just fastest runs. Require no correctness
   regressions and no material latency or resource regressions.
5. Validate that routing searches both typed collections when automatic
   categorization can place evidence in either collection (the retrieval defect
   fixed in this phase); keep fast-profile single-collection behavior explicitly
   labelled.
6. Adopt a native/Rust or other optimization only after exact scoring/tie/filter
   parity and end-to-end improvement, including serialization overhead.

## Reproduce actual benchmark certification

See the full pinned-download and command block in
[`docs/PHASE26_BENCHMARK_CERTIFICATION.md`](archive/phases/PHASE26_BENCHMARK_CERTIFICATION.md)
and [`docs/EVALUATION.md`](EVALUATION.md). The CI smoke gate for the actual BEIR
SciFact controlled baseline runs via:

```bash
gh workflow run benchmark-gates.yml --repo rexdivakar/HippocampAI --ref main
```

For isolated external-service baseline procedures, see
[Phase 2 isolated baseline and profile](archive/phases/PHASE2_BASELINE.md).
