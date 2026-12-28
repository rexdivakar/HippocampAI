## locomo-full-targets quality gate: failed-quality

- Exit code: 1
- Explicit status: `failed-quality` (PASS / threshold-not-met / failed-quality)
- Status artifact: `locomo_full_gate_status.json`
- Failures:
  - artifact missing required field 'results'
  - artifact results missing or not a list
  - recall_at_5=0.611686 < min 0.75
  - by_category.multi_hop.recall_at_5=0.370589 < min 0.5

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| locomo-full-targets | FAIL | docs/benchmarks/phase62-70-certification/locomo_full_engine_metrics.json | artifact missing required field 'results'; artifact results missing or not a list; recall_at_5=0.611686 < min 0.75; by_category.multi_hop.recall_at_5=0.370589 < min 0.5 |
## locomo-full-targets quality gate: threshold-not-met

- Exit code: 1
- Explicit status: `threshold-not-met` (PASS / threshold-not-met / failed-quality)
- Status artifact: `locomo_full_gate_status.json`
- Failures:
  - recall_at_5=0.611686 < min 0.75
  - by_category.multi_hop.recall_at_5=0.370589 < min 0.5

# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| locomo-full-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p70-final/locomo_full_engine/run.json | recall_at_5=0.611686 < min 0.75; by_category.multi_hop.recall_at_5=0.370589 < min 0.5 |
