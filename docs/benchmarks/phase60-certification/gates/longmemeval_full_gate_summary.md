## longmemeval-full-targets quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `gate_status.json`
- Failures:
  - complete_session_coverage_at_5=0.891489 < min 0.92
  - complete_returned_evidence_coverage_at_5=0.614894 < min 0.9

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| longmemeval-full-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/final-lme/run.json | complete_session_coverage_at_5=0.891489 < min 0.92; complete_returned_evidence_coverage_at_5=0.614894 < min 0.9 |
