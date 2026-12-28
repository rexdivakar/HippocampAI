# Phase 66 — Benchmark protocol verification and metric completeness

All benchmark reports now carry process **resource** metrics (`peak_rss_mb`,
`cpu_user_sec`, `cpu_system_sec`, `cpu_total_sec`, `wall_sec`) and a **cost/token**
accounting block (ingestion content tokens, retrieval context token total, QA
answer token total, pricing status, and an optional proxy USD estimate only when
explicit `BENCH_COST_INPUT_PER_MILLION_USD` / `BENCH_COST_OUTPUT_PER_MILLION_USD`
rates are configured). Reports include overall and per-category retrieval, QA,
token-budget, context-token and latency metrics; CSV summaries include
`resource`/`cost` scopes. No provider bill is fabricated when rates are unset.

Machine-readable protocol verification is available with:

```bash
python -m bench.eval.protocols --status
```

| Protocol | Loader / runner | Official protocol recorded | Local verification | Current blocker / limitation |
| --- | --- | --- | --- | --- |
| LongMemEval (LongMemEval-S) | `LongMemEvalDataset`, `bench.eval.run_eval` | `print_retrieval_metrics.py` + QA autoeval | Full 500-sample retrieval/metrics previously verified in Phase 60 artifacts; post-Phase64 runs re-measured in final report; shared-depth ranking protocol recorded | Answer/judge LLM credentials/runtime not configured locally; QA accuracy remains explicitly `-`/unevaluated |
| LoCoMo (LoCoMo10) | `LocomoDataset`, `bench.eval.run_eval` | `task_eval/evaluation.py` (Maharana et al., ACL 2024) | Full 1,986-question adapted retrieval run verified (turn/session modes); Phase 64 adaptive rerank improvement measured on the full set | Judge LLM unavailable; QA score remains unevaluated; official QA gate is not claimed |
| BEIR (SciFact) | `run_beir.load_beir_directory`, `bench.eval.run_beir` | BEIR corpus/queries/qrels IR evaluation (adapted document ingestion) | Full SciFact zip: 5,183 docs, 300 test queries, BM25 controlled run verified (`Recall@5 0.7226`, `nDCG@10 0.6645`, 0 failed; resources/cost fields present); native HippocampAI slice gate covered by CI | Native full engine run is an adapted memory-engine protocol, not an official BEIR leaderboard submission; upstream leaderboard tooling not used |
| MemoryAgentBench | `MemoryAgentBenchDataset`, `bench.eval.run_eval` | Inject-once/query-many competencies | Loader verified against local parquet exports (`mab_conflict.parquet`: 8 rows / 100 questions; `mab_ttl.parquet`: 6 rows / 200 questions) and synthetic fixture; evidence labels honestly remain unevaluated (`[]` upstream) | Official QA accuracy requires answer/judge LLM; no QA score claimed locally |
| LongMemEval-M | None | Dataset/spec not pinned in `bench/comparison-lock.json` | Not available locally | **BLOCKED**: obtain official dataset/script, pin SHA-256/revision in `bench/comparison-lock.json`, add loader; no substitute or fabricated score |
| RULER | `RulerDataset` | Adapted long-context QA chunking | Loader/runner exists | Official generation scoring requires configured answer LLM; not locally certified |
| Optional P1/P2 suites (MTEB, VectorDBBench, ANN-Benchmarks, SWE-bench Verified, k6/Locust) | `bench.eval.optional_suites` | Suite-specific | Availability probes/status artifacts only | Blocked on missing packages/datasets/Docker/services, documented with reproduction commands; no fabricated scores |

## Metric coverage

- Retrieval: recall/hit/precision/MRR/nDCG/MAP at all configured cutoffs,
  separate document/turn/returned-span evidence recall, complete evidence and
  complete session coverage, evidence-spans provenance.
- QA: accuracy/answerable/abstention/score and per-category task averages when a
  judge is configured; unawarded questions are counted as unevaluated.
- Token: measured context tokens per question, per-token-budget coverage tables,
  ingestion content token proxy, QA answer token total, tokenizer method in
  provenance.
- Latency: per-query P50/P95/mean plus bootstrap CIs overall and by category.
- Throughput/resources: ingestion records/s, process peak RSS and CPU/wall time.
- Cost: explicit pricing status; proxy USD cost only with configured rates.

## Honest blockers / reproduction

- **QA judge LLM**: configure `LLM_PROVIDER` / credentials and rerun without
  `--no-qa` (official LoCoMo/LongMemEval/MemoryAgentBench QA is not certified
  without it). Local `llama_cpp` runtime and cached Qwen GGUF were unavailable or
  unusable.
- **LongMemEval-M**: not bundled; follow the reproduction instructions in the
  protocol registry after pinning the official artifact.
- **MemoryAgentBench QA**: provider credentials required for answer/judge model;
  retrieval evidence labels do not exist upstream, so retrieval evidence metrics
  are intentionally absent rather than guessed.
