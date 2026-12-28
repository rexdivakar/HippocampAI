# Phase 37 clean-commit certification artifacts

Actual-dataset retrieval-only preliminary reruns on clean commit
`f49dffe` (`git dirty=False` in provenance), balanced defaults,
`ENABLE_TELEMETRY=false`, `LLM_PROVIDER=none`, `--no-qa`, batch 128, label
`preliminary`, track `B_native_memory_engine`, local disposable Qdrant/Redis,
Apple M-series CPU/MPS. These supersede neither historical artifacts nor
blocked suites; they are the Phase 37 evidence set.

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json`
- `dashboard.json` / `dashboard.csv` / `dashboard_categories.csv` / `dashboard.md`

| Metric | LongMemEval-S full | LoCoMo full 1,986 | Target / status |
| --- | ---: | ---: | --- |
| Recall@5 | 0.9501 | 0.6119 (multi-hop 0.3569) | LME >=0.95 PASS; LoCoMo >=0.75 / multi-hop >=0.50 FAIL |
| Recall@20 | 0.9904 | 0.6809 | LME >=0.99 PASS |
| Complete evidence@5 | 0.9064 | 0.5682 | LME >=0.90 PASS |
| Complete session@5 | 0.8894 | 0.7973 | LME >=0.92 FAIL |
| Returned-evidence complete@5 | 0.4447 | 0.5682 | LME separate 0.90 accounting FAIL |
| Mean context tokens | 3947.5 | 491.2 | LME <=4,096 PASS |
| P50/P95 ms | 70.8 / 207.1 | 44.5 / 54.6 | LME <=100 **FAIL**; LoCoMo <=50 FAIL in this run (Phase 35 nominal 48.9) |
| Ingestion rec/s | 83.0 | 214.6 | LME >=100 **FAIL**; LoCoMo >=200 PASS |
| Failed queries / samples | 0 / 0 | 0 / 0 | PASS |

Key changes: lexical BM25 max-strength fusion, deterministic query planner with
selective rerank depth, ingestion prompt/categorizer micro-optimizations,
correctness hardening. Span-vector retrieval is opt-in (`ENABLE_SPAN_VECTORS`
default false) and is not enabled in these benchmark runs; session-neighbour
candidate expansion was measured to regress LoCoMo and is off by default.
Official QA/judge, LongMemEval-M, competitors, scale, ONNX/CoreML and cloud
certifications remain blocked as listed in the master checklist. Narrative:
[`../../PHASE37_CORRECTNESS_AND_RETRIEVAL_INTELLIGENCE.md`](../../archive/phases/PHASE37_CORRECTNESS_AND_RETRIEVAL_INTELLIGENCE.md).
