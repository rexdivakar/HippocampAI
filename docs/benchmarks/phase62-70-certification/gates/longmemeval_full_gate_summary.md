## longmemeval-full-targets quality gate: failed-quality

- Exit code: 1
- Explicit status: `failed-quality` (PASS / threshold-not-met / failed-quality)
- Status artifact: `longmemeval_full_gate_status.json`
- Failures:
  - artifact missing required field 'results'
  - artifact results missing or not a list
  - complete_session_coverage_at_5=0.891489 < min 0.92
  - complete_returned_evidence_coverage_at_5=0.619149 < min 0.9

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| longmemeval-full-targets | FAIL | docs/benchmarks/phase62-70-certification/longmemeval_full_engine_metrics.json | artifact missing required field 'results'; artifact results missing or not a list; complete_session_coverage_at_5=0.891489 < min 0.92; complete_returned_evidence_coverage_at_5=0.619149 < min 0.9 |
## longmemeval-full-targets quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `longmemeval_full_gate_status.json`
- Failures:
  - complete_session_coverage_at_5=0.891489 < min 0.92
  - complete_returned_evidence_coverage_at_5=0.619149 < min 0.9

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| longmemeval-full-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p70-final/longmemeval_full_engine/run.json | complete_session_coverage_at_5=0.891489 < min 0.92; complete_returned_evidence_coverage_at_5=0.619149 < min 0.9 |
