# Benchmark review fixes

- The comparison matrix intentionally pins the same encoder dependencies across adapters.
  The separate HippocampAI profiling job installs from `uv.lock` with
  `uv sync --locked`, checks the resolved environment and exercises the SDK on that resolution.
  Do not interpret locked profiling latency as a cross-framework comparison.
- Failed profiler reruns clear old phase outputs before execution.
- Native ranking parity uses the real production RRF function, including its
  per-list cutoff and tie ordering. Full-list stress timings explicitly use the
  candidate count as their cutoff. They are not production retrieval timings.
- Main-only research publication checks the measured commit against the current
  default-branch head; stale runs retain their artifacts rather than overwriting
  the public report.
- The SDK contract test checks the exact positional calling convention and defaults
  for existing core methods. Intentional compatible additions require updating
  the contract test alongside documented API changes.

## Phase 26 publication policy

Only actual benchmark datasets with provenance are published. Synthetic
fixtures/`benchmark-results` and fixed-subset/synthetic `comparison-results`
publication jobs are retired from public publication. The CI gate runs the
actual BEIR SciFact controlled baseline; see
`docs/PHASE26_BENCHMARK_CERTIFICATION.md` and `docs/benchmarks/phase26-certification/`.
