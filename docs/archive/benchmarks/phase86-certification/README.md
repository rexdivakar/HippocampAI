# Phase 86 clean-commit certification artifacts

Actual-dataset retrieval-only runs on clean commit `f2def73a72b8f4eeae70ee7d482073d918169ac4`
(`git dirty=False` recorded in every report), balanced defaults,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, `LLM_PROVIDER=none`,
`CACHE_BACKEND=local`, `USER_AUTH_ENABLED=false`, `EMBED_DEVICE=mps`,
`RERANK_DEVICE=mps`, batch 128, disposable local Qdrant `v1.20.4` on
`127.0.0.1:6333`, Apple M2 Pro host. Phase 86 supersedes Phase 62-70 for current
publication; historical Phase 26-70 artifacts remain unchanged.

## Engine reports (Track B native HippocampAI, label `adapted`, class `full_certification`)

- `longmemeval_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `locomo_full_engine.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `beir_scifact_hippocampai.md` / `.summary.csv` / `_metrics.json` / `.raw.json.gz`
- `baselines/longmemeval_bm25_session_*` (same-commit Track A controlled sparse guard)
- `baselines/locomo_bm25_turn_*` (same-commit Track A controlled sparse guard)
- `baselines/beir_scifact_bm25_*` (same-commit Track A controlled sparse guard)
- `p99_latency.json` — deterministic P50/P95/P99 summary computed from packaged
  raw per-question latency values (`bench.eval.stats.latency_summary`; no rerun,
  existing P50/P95 verified by the renderer and P99 read/checked from artifacts)
- `gates/quality_gates.json` / `.md` — quality-gate evaluation output (unmet
  thresholds explicitly `FAIL`, never weakened)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | BEIR SciFact full native |
| --- | ---: | ---: | ---: |
| Recall@5 | 0.9512 | 0.6124 (multi-hop 0.3724) | 0.7329 |
| Recall@10 | 0.9743 | 0.6586 | 0.8044 |
| Recall@20 | 0.9914 | 0.6876 | 0.8602 |
| nDCG@10 | 0.9262 | 0.5585 | 0.6776 |
| Complete evidence@5 | 0.9085 | 0.5682 | 0.7100 |
| Complete session@5 | 0.8915 | 0.7998 | — |
| Complete returned-evidence@5 | 0.9064 | 0.5682 | — |
| Mean context tokens | 3205.4 | 495.4 | 5302.6 |
| P50 / P95 / P99 ms | 96.4/153.7/222.8 | 50.5/67.5/118.1 | 108.4/126.6/243.3 |
| Ingestion rec/s | 75.3 | 256.9 | 21.9 |
| Failed queries / samples | 0/0 | 0/0 | 0/0 |
| Evaluation class | full_certification | full_certification | full_certification |

### Gate outcomes

| Gate / target family | Metric | Target | Measured | Outcome |
| --- | --- | ---: | ---: | --- |
| longmemeval-full-targets | recall_at_5 | >= 0.95 | 0.9512 | PASS |
| longmemeval-full-targets | recall_at_20 | >= 0.99 | 0.9914 | PASS |
| longmemeval-full-targets | complete_session_coverage_at_5 | >= 0.92 | 0.8915 | FAIL |
| longmemeval-full-targets | complete_session_coverage_at_20 | >= 0.9 | 0.9809 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_20 | >= 0.9 | 0.9872 | PASS |
| longmemeval-full-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9064 | PASS |
| longmemeval-engineering-targets | recall_at_5 | >= 0.97 | 0.9512 | FAIL |
| longmemeval-engineering-targets | complete_session_coverage_at_5 | >= 0.95 | 0.8915 | FAIL |
| longmemeval-engineering-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9064 | PASS |
| longmemeval-engineering-targets | latency_p95_ms | <= 100 | 153.7 ms | FAIL |
| longmemeval-engineering-targets | ingestion.records_per_sec | >= 200 | 75.31 rec/s | FAIL |
| locomo-full-targets | recall_at_5 | >= 0.75 | 0.6124 | FAIL |
| locomo-full-targets | by_category.multi_hop.recall_at_5 | >= 0.5 | 0.3724 | FAIL |
| locomo-full-targets | ingestion.records_per_sec | >= 250 | 256.89 rec/s | PASS |
| locomo-engineering-targets | recall_at_5 | >= 0.85 | 0.6124 | FAIL |
| locomo-engineering-targets | by_category.multi_hop.recall_at_5 | >= 0.75 | 0.3724 | FAIL |
| locomo-engineering-targets | latency_p95_ms | <= 50 | 67.5 ms | FAIL |
| locomo-engineering-targets | ingestion.records_per_sec | >= 250 | 256.89 rec/s | PASS |
| locomo-regression-complete-evidence | complete_evidence_coverage_at_5 | >= 0.8 | 0.5682 | FAIL |
| locomo-regression-complete-evidence | complete_session_coverage_at_5 | >= 0.85 | 0.7998 | FAIL |
| beir-scifact-hippocampai-full | recall_at_5 | >= 0.5 | 0.7329 | PASS |
| beir-scifact-hippocampai-full | ndcg_at_k | >= 0.5 | 0.6776 | PASS |
| beir-scifact-bm25 | recall_at_5 | >= 0.65 | 0.7226 | PASS |
| beir-scifact-bm25 | ndcg_at_k | >= 0.6 | 0.6645 | PASS |
| longmemeval performance target | mean_context_tokens | <= 4096 | 3205.4 tokens | PASS |
| longmemeval performance target | latency_p95_ms | <= 100 | 153.7 ms | FAIL |
| longmemeval performance target | records_per_sec | >= 100 | 75.31 rec/s | FAIL |
| locomo performance target | latency_p95_ms | <= 50 | 67.5 ms | FAIL |
| locomo performance target | records_per_sec | >= 250 | 256.89 rec/s | PASS |

Note: the LongMemEval performance target for ingestion is >=100 rec/s while the
stricter engineering gate requires >=200 rec/s; both thresholds are evaluated
separately above so there is no documentation ambiguity.

### Same-commit Track A controlled BM25 baselines (kept separate, never merged)

| Dataset | Engine | Recall@5 | Recall@20 | nDCG@10 | Complete evidence@5 | P50 / P95 / P99 ms | Ingestion rec/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S BM25 (session) | BM25 sparse | 0.9180 | 0.9809 | 0.8928 | 0.8511 | 8.6/9.3/10.5 | 5521.8 |
| LoCoMo BM25 (turn) | BM25 sparse | 0.4853 | 0.6358 | 0.4232 | 0.4541 | 4.5/5.4/5.7 | 219041.4 |
| BEIR SciFact BM25 (document) | BM25 sparse | 0.7226 | 0.8259 | 0.6645 | 0.7000 | 169.3/184.1/300.3 | 39616.4 |

**Honest status (clean commit `f2def73`, `dirty=False`):** LongMemEval full gate FAIL (complete session@5 0.8915 vs target >=0.92; passes: Recall@5 0.9512 >=0.95, Recall@20 0.9914 >=0.99, complete evidence@5 0.9085 >=0.90, complete returned-evidence@5 0.9064 >=0.90, complete session@20 0.9809 >=0.90, complete evidence@20 0.9872 >=0.90). Engineering gate FAIL (Recall@5 0.9512 vs >=0.97; complete session@5 0.8915 vs >=0.95; P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=200 rec/s; complete returned-evidence@5 0.9064 >=0.90 PASS). Performance targets FAIL (P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=100 rec/s; mean context tokens 3205.4 <=4096 PASS). LoCoMo full gate FAIL (Recall@5 0.6124 vs >=0.75; multi-hop Recall@5 0.3724 vs >=0.50; ingestion 256.89 rec/s >=250 PASS). LoCoMo engineering gate FAIL (Recall@5 0.6124 vs >=0.85; multi-hop 0.3724 vs >=0.75; P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). Regression guard FAIL (complete evidence@5 0.5682 vs >=0.80; complete session@5 0.7998 vs >=0.85). Performance targets FAIL (P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). BEIR SciFact native adapted nDCG@10 0.6776 beats same-commit BM25 0.6645 (historical dense/hybrid controls 0.7200/0.7199); BEIR native and required BM25 gates PASS. Zero failed queries/samples (0/0) across all primary runs; official QA/abstention accuracy is unevaluated (no answer/judge LLM configured); competitor engines remain BLOCKED/blocked_unverified with no fabricated scores.

QA accuracy columns are unevaluated because no answer/judge LLM is configured;
no QA score is fabricated. Competitor engines remain explicitly
`BLOCKED`/`blocked_unverified` (see `docs/PHASE67_COMPETITOR_READINESS.md`).
LongMemEval-M, official MemoryAgentBench QA, 1M-10M real-infrastructure scale
and external k6/Locust generators remain blocked/documented; Phase 85's isolated
local HTTP API + Qdrant load test (`docs/benchmarks/phase85/loadtest_api_qdrant.json`)
is recorded as a local substitute only, not production capacity.

See [`docs/PHASE86_FINAL_CERTIFICATION.md`](../../engineering/PHASE86_FINAL_CERTIFICATION.md),
[`docs/PHASE85_TESTING_CERTIFICATION.md`](../../engineering/PHASE85_TESTING_CERTIFICATION.md),
[`docs/PHASE84_PERFORMANCE.md`](../../engineering/PHASE84_PERFORMANCE.md),
[`docs/PHASE83_RETRIEVAL_QUALITY.md`](../../engineering/PHASE83_RETRIEVAL_QUALITY.md) and
[`docs/benchmarks.md`](../../engineering/BENCHMARKS_PAGE_LEGACY.md).
