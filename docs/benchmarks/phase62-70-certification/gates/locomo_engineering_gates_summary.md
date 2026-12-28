## locomo-engineering-targets quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `locomo_engineering_gates_status.json`
- Failures:
  - recall_at_5=0.611686 < min 0.85
  - by_category.multi_hop.recall_at_5=0.370589 < min 0.75
  - latency_p95_ms=75.6098 > max 50.0

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| locomo-engineering-targets | FAIL | .p80-gate-tmp/locomo_full_engine.json | recall_at_5=0.611686 < min 0.85; by_category.multi_hop.recall_at_5=0.370589 < min 0.75; latency_p95_ms=75.6098 > max 50.0 |
