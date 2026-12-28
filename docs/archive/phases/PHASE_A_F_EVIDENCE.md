# Historical Phase A–F internal profiling (not published benchmarks)

> **Historical internal engineering record.** These profiling runs were part
> of merged PR #95 (Phase A–F) and used generated/synthetic fixtures, smoke
> workloads and a six-question LongMemEval subset. They were internal
> regression/performance diagnostics, not industry-standard benchmark results.
> The generated synthetic/small-subset profiling artifacts and tables were
> removed from public documentation in Phase 26 to keep publication restricted
> to actual benchmark datasets. Historical details remain available in git
> history at commit `f07764c` (PR #95).

Current reproducible actual-dataset certification is in
[`docs/PHASE26_BENCHMARK_CERTIFICATION.md`](PHASE26_BENCHMARK_CERTIFICATION.md)
with raw artifacts and dashboard under
[`docs/benchmarks/phase26-certification/`](../../benchmarks/phase26-certification).

What Phase A–F contributed to the current engine (implementation history only;
no benchmark numbers are claimed here):

- persistent FTS5 lexical store with durable tenant version/change-log sync
  (migration `0005`; see [`docs/MIGRATIONS.md`](../../MIGRATIONS.md));
- bounded per-tenant caches, single-collection routing plus fallback (Phases 26
  later fixed balanced/deep to search both typed collections) and fast/balanced/
  deep budget paths;
- calibrated rerank gating, exact-identifier handling, duplicate collapse and
  session diversity, and batch SDK/REST ingestion;
- internal cProfile/flamegraph and model-backend fallback investigations
  retained only in git history.

Synthetic fixture utilities under `bench/` remain for local regression testing
and CI plumbing but are not benchmark publication sources. Do not cite them as
industry benchmark evidence.
