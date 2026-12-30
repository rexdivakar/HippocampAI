## longmemeval-engineering-targets quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `longmemeval_engineering_gates_status.json`
- Failures:
  - recall_at_5=0.95117 < min 0.97
  - complete_session_coverage_at_5=0.891489 < min 0.95
  - complete_returned_evidence_coverage_at_5=0.619149 < min 0.9
  - latency_p95_ms=139.082 > max 100.0
  - ingestion.records_per_sec=77.5048 < min 200.0

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| longmemeval-engineering-targets | FAIL | .p80-gate-tmp/longmemeval_full_engine.json | recall_at_5=0.95117 < min 0.97; complete_session_coverage_at_5=0.891489 < min 0.95; complete_returned_evidence_coverage_at_5=0.619149 < min 0.9; latency_p95_ms=139.082 > max 100.0; ingestion.records_per_sec=77.5048 < min 200.0 |
