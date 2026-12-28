## beir-scifact-bm25 quality gate: failed-quality

- Exit code: 1
- Explicit status: `failed-quality` (PASS / threshold-not-met / failed-quality)
- Status artifact: `beir_scifact_bm25_gate_status.json`
- Failures:
  - artifact missing required field 'results'
  - artifact results missing or not a list

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| beir-scifact-bm25 | FAIL | docs/benchmarks/phase62-70-certification/baselines/beir_scifact_bm25_metrics.json | artifact missing required field 'results'; artifact results missing or not a list |
## beir-scifact-bm25 quality gate: PASS

- Exit code: 0
- Explicit status: `PASS` (PASS / threshold-not-met / failed-quality)
- Status artifact: `beir_scifact_bm25_gate_status.json`

# Benchmark quality gates

- Overall: **PASS**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| beir-scifact-bm25 | PASS | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p70-final/beir_scifact_bm25/run.json | - |
