# Phase 2 isolated baseline and profile (historical internal record)

> **Historical internal engineering note, not a published benchmark.** The
> Phase 2 run (2026-12-25) used a generated synthetic smoke workload on an
> isolated disposable Qdrant/Redis instance to validate the benchmark runner and
> profile hotspots. Its synthetic artifact files were removed from public
> documentation in Phase 26; see git history at commit `f9786c8` (or PR #68)
> for the original internal record.

Current benchmark publications use actual datasets only:
[`docs/PHASE26_BENCHMARK_CERTIFICATION.md`](PHASE26_BENCHMARK_CERTIFICATION.md)
and [`docs/benchmarks/phase26-certification/`](../../benchmarks/phase26-certification).

The guarded runner `bench/run_isolated_baseline.py` remains available for
internal smoke checks (requires `BASELINE_ALLOW_REMOTE=1` for non-loopback
services, uses a unique `phase2bench_` namespace and removes only collections it
created). It is not an industry benchmark and its generated workload must not be
published as one.
