## locomo-regression-complete-evidence quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `locomo_regression_complete_evidence_status.json`
- Failures:
  - complete_evidence_coverage_at_5=0.56817 < min 0.8
  - complete_session_coverage_at_5=0.799797 < min 0.85

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| locomo-regression-complete-evidence | FAIL | .p80-gate-tmp/locomo_full_engine.json | complete_evidence_coverage_at_5=0.56817 < min 0.8; complete_session_coverage_at_5=0.799797 < min 0.85 |
