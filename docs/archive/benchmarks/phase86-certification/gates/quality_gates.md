# Benchmark quality gates

- Overall: **FAIL**

| Gate | Status | Report | Failures |
| --- | --- | --- | --- |
| longmemeval-full-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/longmemeval_full_engine/run.json | complete_session_coverage_at_5=0.891489 < min 0.92 |
| locomo-full-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/locomo_full_engine/run.json | recall_at_5=0.612447 < min 0.75; by_category.multi_hop.recall_at_5=0.372387 < min 0.5 |
| beir-scifact-bm25 | PASS | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/baselines/beir_scifact_bm25/run.json | - |
| beir-scifact-hippocampai-full | PASS | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/beir_scifact_hippocampai/run.json | - |
| longmemeval-engineering-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/longmemeval_full_engine/run.json | recall_at_5=0.95117 < min 0.97; complete_session_coverage_at_5=0.891489 < min 0.95; latency_p95_ms=153.74 > max 100.0; ingestion.records_per_sec=75.3121 < min 200.0 |
| locomo-engineering-targets | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/locomo_full_engine/run.json | recall_at_5=0.612447 < min 0.85; by_category.multi_hop.recall_at_5=0.372387 < min 0.75; latency_p95_ms=67.4867 > max 50.0 |
| locomo-regression-complete-evidence | FAIL | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p86-final/locomo_full_engine/run.json | complete_evidence_coverage_at_5=0.56817 < min 0.8; complete_session_coverage_at_5=0.799797 < min 0.85 |
