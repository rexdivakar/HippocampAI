# Phase 38 clean-commit certification artifacts

Actual-dataset retrieval-only preliminary reruns on clean commit `9a8714c`
(`git dirty=False` in provenance), balanced defaults, `ENABLE_TELEMETRY=false`,
`LLM_PROVIDER=none`, `ENABLE_SPAN_VECTORS=false`, `--no-qa`, batch 128, label
`preliminary`, track `B_native_memory_engine`, local disposable Qdrant/Redis,
Apple M-series with reranker auto-selected `mps:0`. These supersede neither
historical artifacts nor blocked suites; they are the Phase 38 evidence set.

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `dashboard.json` / `dashboard.csv` / `dashboard_categories.csv` / `dashboard.md`
- `latency/*.json`: controlled diagnostic breakdown (`bench/latency_breakdown.py`,
  clean commit `3d06f44`): explicit CPU/MPS, default auto device, synthetic CPU
  burner, and calibrated reranking gate on a 5-sample LongMemEval subset (not a
  certification benchmark)
- Calibration artifact: `bench/calibration/pre_rerank_calibration.json` (and
  runtime copy) from actual local BEIR SciFact corpus/queries/qrels with
  fit/threshold/held-out splits; see provenance inside the JSON and
  `docs/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md`.

| Metric | LongMemEval-S full | LoCoMo full 1,986 | Target / status |
| --- | ---: | ---: | --- |
| Recall@5 | **0.9522** | **0.6103** (multi-hop 0.3580) | LME >=0.95 PASS; LoCoMo >=0.75 / multi-hop >=0.50 FAIL |
| Recall@20 | **0.9925** | **0.6813** | LME >=0.99 PASS |
| Complete evidence@5 | **0.9085** | **0.5666** | LME >=0.90 PASS |
| Complete session@5 | **0.8915** | **0.7957** | LME >=0.92 FAIL |
| Returned-evidence complete@5 | **0.4468** | **0.5666** | LME separate 0.90 FAIL |
| Mean context tokens | **3949.9** | **490.9** | LME <=4,096 PASS |
| P50/P95 ms | **83.5 / 218.2** | **49.8 / 61.2** | LME <=100 FAIL; LoCoMo <=50 FAIL |
| Ingestion rec/s | **97.9** | **250.7** | LME >=100 FAIL (run variance; intermediate 102.2); LoCoMo >=200 PASS |
| Failed queries / samples | 0 / 0 | 0 / 0 | PASS |

Controlled latency diagnostic: default auto reranker device was `mps:0`
(P50/P95/P99 64.7/70.1/70.3 ms); explicit CPU was 150.7/162.6/170.8 ms;
calibrated gating skipped reranking on 9 of 16 calls (140 vs 320 pairs, median
150.7→47.9 ms) while leaving the uncapped tail unchanged. Full-run P95 218.2 ms
therefore remains a production-scale tail/state issue, not a simple MPS
inference variance claim. Span-vectors-enabled full-dataset certification was
not run and remains pending. Official QA/judge, LongMemEval-M, competitors,
100K–10M/concurrency 128–256, full BEIR, ONNX/CoreML and cloud/Sonar remain
blocked as tracked in the checklist. Narrative:
[`docs/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md`](../../archive/phases/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md).
