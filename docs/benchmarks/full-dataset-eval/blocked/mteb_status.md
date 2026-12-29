# Optional suite status: mteb

- **Status:** BLOCKED
- **Title:** MTEB retrieval/embedding benchmark
- **Available:** False
- **Dependency/package:** mteb
- **Command:** `pip install mteb && python -m bench.eval.optional_suites --suite mteb --output DIR --model-name BAAI/bge-small-en-v1.5 --tasks <task1,task2>`
- **Note:** Uses the same configured embedding model; task list must be supplied.
