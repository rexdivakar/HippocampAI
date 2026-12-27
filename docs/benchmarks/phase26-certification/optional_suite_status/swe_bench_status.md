# Optional suite status: swe_bench

- **Status:** BLOCKED
- **Title:** SWE-bench Verified end-to-end coding-agent experiment
- **Available:** False
- **Dependency/package:** swebench
- **Command:** `pip install swebench && python -m bench.eval.optional_suites --suite swe_bench --output DIR --predictions PREDICTIONS.jsonl --workers 4 [--run-id ID] [--dataset-name princeton-nlp/SWE-bench_Verified]`
- **Note:** Official evaluation requires Docker images, patched SWE-bench harness, a coding agent and predictions JSONL; no local score is claimed.
