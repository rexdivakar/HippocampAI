# Benchmarks

HippocampAI publishes benchmark evidence only on **actual benchmark datasets**
with recorded provenance. Synthetic fixtures and Phase 68 profiler runs in `bench/`
are unit/CI plumbing or internal profiling utilities; they are not published
industry benchmark scores. All primary runs below are **retrieval-only adapted
protocols** and are **not** end-to-end answer accuracy.

Latest certification: [Phase 92 artifacts](../../benchmarks/full-dataset-eval/README.md) ·
[Phase 92 final report](PHASE92_BENCHMARK_EVALUATION.md) ·
[Phase 86 artifacts (historical)](../benchmarks/phase86-certification/README.md) ·
[Phase 86 final report (historical)](PHASE86_FINAL_CERTIFICATION.md) ·
[Phase 62–70 artifacts (historical)](../benchmarks/phase62-70-certification/README.md) ·
[Phase 62–70 narrative](PHASE62_70_CERTIFICATION.md) ·
[Phase 66 protocols](PHASE66_BENCHMARK_PROTOCOLS.md) ·
[Phase 67 competitor readiness](PHASE67_COMPETITOR_READINESS.md) ·
[Phase 68 scale/concurrency](PHASE68_SCALE_CONCURRENCY.md) ·
[Phase 69 reliability](PHASE69_RELIABILITY.md) ·
[historical archive](../README.md).

## Phase 92 clean-commit measurements (commit `08cf295`, `dirty=False`)

Actual-dataset retrieval-only runs (`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`,
`ENABLE_SPAN_VECTORS=false`, `CACHE_BACKEND=local`, `EMBED_DEVICE=mps`,
`RERANK_DEVICE=mps`, batch 128, fresh disposable local Qdrant `v1.20.4` storage
and SQLite state per run, Apple M2 Pro 16 GB). Raw per-question reports, 95%
confidence intervals, repeated-run variability, P50/P95/P99 summaries, exact
commands and blocked suite statuses are under
[`benchmarks/phase92-benchmarks/`](../../benchmarks/full-dataset-eval/README.md);
narrative is in [PHASE92_BENCHMARK_EVALUATION.md](PHASE92_BENCHMARK_EVALUATION.md).
Fresh same-commit Track A BM25 controls are included there (tracks kept separate).
Additional BEIR NFCorpus (3,633 docs / 323 test queries) and MemoryAgentBench
Conflict Resolution (8 rows / 800 questions; retrieval-only, QA blocked) are
adapted retrieval-only measurements, not official leaderboard or QA scores.

<!-- BENCHMARK_DETAIL_TABLE_START -->
| Dataset / track | Engine | Recall@5 [95% CI] | Recall@10 | Recall@20 | nDCG@10 | Complete evidence@5 | Complete session@5 | Context tokens | P50 / P95 / P99 ms | Ingestion rec/s | Failed q/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S full 500 | HippocampAI native | 0.9533 [0.9371, 0.9668] | 0.9764 | 0.9935 | 0.9284 [0.9128, 0.9446] | 0.9106 | 0.8936 | 3204.9 | 87.1 / 153.0 / 197.4 | 79.6 | 0/0 |
| LongMemEval-S full 500 | BM25 sparse control | 0.9180 [0.8978, 0.9381] | 0.9533 | 0.9809 | 0.8928 [0.8735, 0.9125] | 0.8511 | 0.8340 | 32464.3 | 8.5 / 9.2 / 10.5 | 5551.5 | 0/0 |
| LoCoMo full 1,986 QA | HippocampAI native | 0.6178 [0.5976, 0.6371] | 0.6659 | 0.6920 | 0.5632 [0.5451, 0.5811] | 0.5743 | 0.7988 | 496.2 | 33.9 / 48.1 / 80.0 | 259.6 | 0/0 |
| LoCoMo full 1,986 QA | BM25 sparse control | 0.4853 [0.4632, 0.5072] | 0.5640 | 0.6358 | 0.4232 [0.4053, 0.4413] | 0.4541 | 0.7628 | 474.8 | 4.4 / 5.3 / 5.6 | 211387.9 | 0/0 |
| BEIR SciFact full (5,183 docs / 300 q) | HippocampAI native (adapted) | 0.7343 [0.6841, 0.7796] | 0.8044 | 0.8602 | 0.6783 [0.6341, 0.7219] | 0.7100 | unevaluated | 5302.8 | 54.3 / 72.0 / 129.7 | 37.7 | 0/0 |
| BEIR SciFact full (5,183 docs / 300 q) | BM25 sparse control | 0.7226 [0.6697, 0.7712] | 0.7849 | 0.8259 | 0.6645 [0.6179, 0.7070] | 0.7000 | unevaluated | 7908.9 | 166.2 / 177.7 / 295.0 | 38395.5 | 0/0 |
| BEIR NFCorpus full (3,633 docs / 323 q) | HippocampAI native (adapted) | 0.1215 [0.0978, 0.1465] | 0.1567 | 0.1812 | 0.3220 [0.2875, 0.3579] | 0.0372 | unevaluated | 4956.9 | 40.1 / 59.5 / 142.6 | 37.9 | 0/0 |
| BEIR NFCorpus full (3,633 docs / 323 q) | BM25 sparse control | 0.1204 [0.0946, 0.1448] | 0.1525 | 0.1775 | 0.3107 [0.2770, 0.3457] | 0.0402 | unevaluated | 6124.5 | 118.5 / 123.6 / 135.8 | 37531.1 | 0/0 |
| MemoryAgentBench Conflict Resolution (8 rows / 800 q; retrieval-only, QA blocked) | HippocampAI native (adapted) | unevaluated | unevaluated | unevaluated | unevaluated | unevaluated | unevaluated | 2883.5 | 37.9 / 51.8 / 75.5 | 115.6 | 0/0 |
| MemoryAgentBench Conflict Resolution (8 rows / 800 q; retrieval-only, QA blocked) | BM25 sparse control | unevaluated | unevaluated | unevaluated | unevaluated | unevaluated | unevaluated | 3004.3 | 5.1 / 29.6 / 31.0 | 38261.0 | 0/0 |

Retrieval-only adapted protocol (no answer/judge LLM). `unevaluated` in MemoryAgentBench retrieval columns means upstream exports contain no per-chunk gold evidence labels; QA accuracy for LongMemEval/LoCoMo/MemoryAgentBench is BLOCKED and not claimed. Confidence intervals are 95% percentile bootstrap intervals recorded in each artifact's provenance; repeated-run variability is reported separately. Tracks A (controlled retrieval controls) and B (native memory engine) are kept separate and never merged into one leaderboard.
<!-- BENCHMARK_DETAIL_TABLE_END -->

### Gate outcomes (unchanged thresholds; unmet = FAIL)

<!-- BENCHMARK_GATES_TABLE_START -->
| Gate / target family | Metric | Target | Measured | Outcome |
| --- | --- | ---: | ---: | --- |
| longmemeval-full-targets | recall_at_5 | >= 0.95 | 0.9533 | PASS |
| longmemeval-full-targets | recall_at_20 | >= 0.99 | 0.9935 | PASS |
| longmemeval-full-targets | complete_session_coverage_at_5 | >= 0.92 | 0.8936 | FAIL |
| longmemeval-full-targets | complete_session_coverage_at_20 | >= 0.9 | 0.9830 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_5 | >= 0.9 | 0.9106 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_20 | >= 0.9 | 0.9894 | PASS |
| longmemeval-full-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS |
| locomo-full-targets | recall_at_5 | >= 0.75 | 0.6178 | FAIL |
| locomo-full-targets | by_category.multi_hop.recall_at_5 | >= 0.5 | 0.3705 | FAIL |
| locomo-full-targets | ingestion.records_per_sec | >= 250 | 259.61 rec/s | PASS |
| beir-scifact-bm25 | recall_at_5 | >= 0.65 | 0.7226 | PASS |
| beir-scifact-bm25 | ndcg_at_k | >= 0.6 | 0.6645 | PASS |
| beir-scifact-hippocampai-full | recall_at_5 | >= 0.5 | 0.7343 | PASS |
| beir-scifact-hippocampai-full | ndcg_at_k | >= 0.5 | 0.6783 | PASS |
| longmemeval-engineering-targets | recall_at_5 | >= 0.97 | 0.9533 | FAIL |
| longmemeval-engineering-targets | complete_session_coverage_at_5 | >= 0.95 | 0.8936 | FAIL |
| longmemeval-engineering-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS |
| longmemeval-engineering-targets | latency_p95_ms | <= 100 | 153.0 ms | FAIL |
| longmemeval-engineering-targets | ingestion.records_per_sec | >= 200 | 79.64 rec/s | FAIL |
| locomo-engineering-targets | recall_at_5 | >= 0.85 | 0.6178 | FAIL |
| locomo-engineering-targets | by_category.multi_hop.recall_at_5 | >= 0.75 | 0.3705 | FAIL |
| locomo-engineering-targets | latency_p95_ms | <= 50 | 48.1 ms | PASS |
| locomo-engineering-targets | ingestion.records_per_sec | >= 250 | 259.61 rec/s | PASS |
| locomo-regression-complete-evidence | complete_evidence_coverage_at_5 | >= 0.8 | 0.5743 | FAIL |
| locomo-regression-complete-evidence | complete_session_coverage_at_5 | >= 0.85 | 0.7988 | FAIL |
| longmemeval performance target | mean_context_tokens | <= 4096 | 3204.9 tokens | PASS |
| longmemeval performance target | latency_p95_ms | <= 100 | 153.0 ms | FAIL |
| longmemeval performance target | records_per_sec | >= 100 | 79.64 rec/s | FAIL |
| locomo performance target | latency_p95_ms | <= 50 | 48.1 ms | PASS |
| locomo performance target | records_per_sec | >= 250 | 259.61 rec/s | PASS |
<!-- BENCHMARK_GATES_TABLE_END -->

### Run-to-run variability (two independent clean-state full runs)

<!-- BENCHMARK_VARIABILITY_TABLE_START -->
| Benchmark | Metric | Run 1 | Run 2 | Delta | Std dev | Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| locomo | complete_evidence_coverage_at_5 | 0.5743 | 0.5758 | +0.0015 | 0.0011 | 0.0015 |
| locomo | complete_session_coverage_at_5 | 0.7988 | 0.7962 | -0.0025 | 0.0018 | 0.0025 |
| locomo | ingestion_duration_sec | 22.6569 | 22.4332 | -0.2237 | 0.1582 | 0.2237 |
| locomo | latency_p50_ms | 33.87 ms | 33.63 ms | -0.24 ms | 0.17 | 0.24 |
| locomo | latency_p95_ms | 48.11 ms | 46.78 ms | -1.33 ms | 0.94 | 1.33 |
| locomo | latency_p99_ms | 80.01 ms | 79.78 ms | -0.22 ms | 0.16 | 0.22 |
| locomo | mean_context_tokens | 496.1682 | 495.6913 | -0.4768 | 0.3372 | 0.4768 |
| locomo | ndcg_at_k | 0.5632 | 0.5634 | +0.0002 | 0.0001 | 0.0002 |
| locomo | recall_at_10 | 0.6659 | 0.6652 | -0.0007 | 0.0005 | 0.0007 |
| locomo | recall_at_20 | 0.6920 | 0.6916 | -0.0003 | 0.0002 | 0.0003 |
| locomo | recall_at_5 | 0.6178 | 0.6188 | +0.0010 | 0.0007 | 0.0010 |
| locomo | records_per_sec | 259.61 rec/s | 262.20 rec/s | +2.59 rec/s | 1.83 | 2.59 |
| longmemeval | complete_evidence_coverage_at_5 | 0.9106 | 0.9106 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | complete_session_coverage_at_5 | 0.8936 | 0.8936 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | ingestion_duration_sec | 299.7022 | 287.4431 | -12.2591 | 8.6685 | 12.2591 |
| longmemeval | latency_p50_ms | 87.12 ms | 83.28 ms | -3.84 ms | 2.72 | 3.84 |
| longmemeval | latency_p95_ms | 153.04 ms | 127.15 ms | -25.90 ms | 18.31 | 25.90 |
| longmemeval | latency_p99_ms | 197.39 ms | 187.79 ms | -9.59 ms | 6.78 | 9.59 |
| longmemeval | mean_context_tokens | 3204.8780 | 3203.7360 | -1.1420 | 0.8075 | 1.1420 |
| longmemeval | ndcg_at_k | 0.9284 | 0.9284 | -0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_10 | 0.9764 | 0.9764 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_20 | 0.9935 | 0.9935 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_5 | 0.9533 | 0.9540 | +0.0007 | 0.0005 | 0.0007 |
| longmemeval | records_per_sec | 79.64 rec/s | 83.03 rec/s | +3.40 rec/s | 2.40 | 3.40 |
<!-- BENCHMARK_VARIABILITY_TABLE_END -->

### Blocked / partial evaluations (no scores fabricated)

<!-- BENCHMARK_BLOCKED_TABLE_START -->
| Comparison / suite | Status | Reason |
| --- | --- | --- |
| Official QA answer/judge accuracy (LongMemEval/LoCoMo/MemoryAgentBench) | BLOCKED | No answer/judge LLM credentials or local runtime configured; all reported metrics are retrieval-only adapted-protocol measurements, not answer accuracy. |
| LongMemEval-M | BLOCKED | Official dataset/spec not available or pinned in bench/comparison-lock.json; no substitute dataset or score is claimed. |
| Competitor engine runs (Mem0, Zep, LangGraph, Graphiti, Letta, MemOS, Cognee, Supermemory) | BLOCKED | Optional packages/credentials/Neo4j services unavailable locally; workflow pins remain recorded in .github/workflows/memory-comparison.yml and optional runner availability artifacts; no scores are fabricated. |
| MemoryAgentBench QA accuracy and remaining competencies | PARTIAL/BLOCKED | Conflict Resolution (8 rows / 800 q) is ingested and queried retrieval-only; official QA accuracy requires an answer/judge LLM and upstream exports have no per-chunk gold evidence labels. Accurate Retrieval, Long-Range Understanding and Test-Time Learning exceed local compute budget for full runs and remain blocked. |
| 1M-10M real infrastructure scale and external k6/Locust load tests | BLOCKED | Local capacity cannot certify 1M/10M tiers and k6/Locust binaries are unavailable; Phase 91 local isolated HTTP API+Qdrant load substitute is recorded separately and is not production capacity. |
<!-- BENCHMARK_BLOCKED_TABLE_END -->

The deterministic publication pipeline (`bench/benchmark_manifest.json` →
`bench/generate_readme_charts.py`) generates the marked tables above and all
charts from measured EvalReport artifacts; CI runs
`python -m bench.generate_readme_charts --check` to fail stale charts/tables.
The README embeds only the compact summary; detailed charts live on this page.

![Benchmark summary](../assets/charts/benchmark-summary.svg)

### Detailed charts (retrieval-only adapted protocol)

![LongMemEval targets](../assets/charts/longmemeval-targets.svg)

![LoCoMo targets](../assets/charts/locomo-targets.svg)

![Ingestion throughput and latency](../assets/charts/performance-targets.svg)

![Recall vs latency](../assets/charts/recall-latency-pareto.svg)

![Controlled baseline comparison](../assets/charts/engine-comparison.svg)

## Historical Phase 86 clean-commit measurements (commit `f2def73`, `dirty=False`)

Actual-dataset retrieval-only runs (`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`,
`ENABLE_SPAN_VECTORS=false`, `CACHE_BACKEND=local`, `EMBED_DEVICE=mps`,
`RERANK_DEVICE=mps`, balanced defaults, batch 128, disposable local Qdrant
`v1.20.4` on `127.0.0.1:6333`, Apple M2 Pro 16 GB). Raw per-question reports and
`p99_latency.json` are under
[`benchmarks/phase86-certification/`](../benchmarks/phase86-certification/README.md).
Fresh same-commit Track A BM25 baselines are included there (tracks kept separate).

| Dataset | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | Returned evidence@5 (complete) | Context tokens | P50/P95/P99 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LongMemEval-S full 500 | 0.9512 | 0.9914 | 0.9085 | 0.8915 | 0.9064 | 3205.4 | 96.4/153.7/222.8 | 75.3 |
| LoCoMo full 1,986 QA | 0.6124 (multi-hop 0.3724) | 0.6876 | 0.5682 | 0.7998 | 0.5682 | 495.4 | 50.5/67.5/118.1 | 256.9 |
| BEIR SciFact full native (adapted, 5,183 docs / 300 q) | 0.7329 | 0.8602 | 0.7100 | — | — | 5302.6 | 108.4/126.6/243.3 | 21.9 |

**Honest status (clean commit `f2def73`, `dirty=False`):** LongMemEval full gate FAIL (complete session@5 0.8915 vs target >=0.92; passes: Recall@5 0.9512 >=0.95, Recall@20 0.9914 >=0.99, complete evidence@5 0.9085 >=0.90, complete returned-evidence@5 0.9064 >=0.90, complete session@20 0.9809 >=0.90, complete evidence@20 0.9872 >=0.90). Engineering gate FAIL (Recall@5 0.9512 vs >=0.97; complete session@5 0.8915 vs >=0.95; P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=200 rec/s; complete returned-evidence@5 0.9064 >=0.90 PASS). Performance targets FAIL (P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=100 rec/s; mean context tokens 3205.4 <=4096 PASS). LoCoMo full gate FAIL (Recall@5 0.6124 vs >=0.75; multi-hop Recall@5 0.3724 vs >=0.50; ingestion 256.89 rec/s >=250 PASS). LoCoMo engineering gate FAIL (Recall@5 0.6124 vs >=0.85; multi-hop 0.3724 vs >=0.75; P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). Regression guard FAIL (complete evidence@5 0.5682 vs >=0.80; complete session@5 0.7998 vs >=0.85). Performance targets FAIL (P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). BEIR SciFact native adapted nDCG@10 0.6776 beats same-commit BM25 0.6645 (historical dense/hybrid controls 0.7200/0.7199); BEIR native and required BM25 gates PASS. Zero failed queries/samples (0/0) across all primary runs; official QA/abstention accuracy is unevaluated (no answer/judge LLM configured); competitor engines remain BLOCKED/blocked_unverified with no fabricated scores.

### Detailed charts (retrieval-only adapted protocol)

![LongMemEval targets](../assets/charts/longmemeval-targets.svg)

![LoCoMo targets](../assets/charts/locomo-targets.svg)

![Ingestion throughput and latency](../assets/charts/performance-targets.svg)

![Recall vs latency](../assets/charts/recall-latency-pareto.svg)

![Controlled baseline comparison](../assets/charts/engine-comparison.svg)

## Historical Phase 62–70 clean-commit measurements (commit `6965dc8`, `dirty=False`)

Actual-dataset retrieval-only runs (`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`,
`ENABLE_SPAN_VECTORS=false`, `CACHE_BACKEND=local`, balanced defaults, batch 128,
disposable local Qdrant on `127.0.0.1:6333`, Apple M2 Pro 16 GB). Raw per-question
reports, P99 summary (`p99_latency.json`) and dashboard/gates are under
[`benchmarks/phase62-70-certification/`](../benchmarks/phase62-70-certification/README.md) (historical).
Fresh same-commit Track A BM25 baselines are included there (tracks are kept
separate and never merged).

| Dataset | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | Returned evidence@5 (complete) | Context tokens | P50/P95/P99 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LongMemEval-S full 500 | **0.9512** | **0.9914** | **0.9085** | 0.8915 | 0.6191 | 4216.6 | 91.3 / 139.1 / 211.6 | 77.5 |
| LoCoMo full 1,986 QA | 0.6117 (multi-hop 0.3706) | 0.6894 | 0.5682 | 0.7998 | 0.5682 | 495.7 | 56.9 / 75.6 / 133.8 | 243.7 |
| BEIR SciFact full native (adapted, 5,183 docs / 300 q) | **0.7329** | **0.8602** | 0.7100 | — | — | 5929.5 | 149.5 / 207.4 / 281.7 | 21.4 |

P99 values are deterministically computed from packaged clean raw per-question
`latency_ms` by `bench/p99_from_raw.py` (`p99_latency.json`); P50/P95 recomputation
matches the clean metrics artifacts exactly and no benchmark rerun is implied.

Honest target status: LongMemEval Recall@5/Recall@20/complete-evidence@5 pass;
complete-session@5 (0.8915 <0.92), complete returned-evidence@5 (0.6191 <0.90),
mean context tokens (4216.6 >4096), P95 (139.1 >100 ms) and ingestion (77.5 <100
rec/s) fail. LoCoMo recall/multi-hop (0.6117/0.3706 vs 0.75/0.50), P95 (75.6 vs
50 ms) and ingestion (243.7 vs 250 rec/s) fail. BEIR SciFact native adapted
protocol passes its optional gate thresholds and beats fresh BM25
(R@5 0.7226 / nDCG@10 0.6645) but remains below historical dense/hybrid controls
(nDCG@10 0.7200/0.7199), and is not an official BEIR leaderboard submission.
Zero failed queries/samples occurred. Strict LME/LoCoMo gates explicitly record
`threshold-not-met`; BEIR SciFact BM25 required gate passes. QA/abstention
accuracy is unevaluated (no answer/judge LLM configured); competitor engines are
explicitly `BLOCKED`/`blocked_unverified` (no scores fabricated).

### Detailed charts (retrieval-only adapted protocol)

![LongMemEval targets](../assets/charts/longmemeval-targets.svg)

![LoCoMo targets](../assets/charts/locomo-targets.svg)

![Ingestion throughput and latency](../assets/charts/performance-targets.svg)

![Recall vs latency](../assets/charts/recall-latency-pareto.svg)

![Controlled baseline comparison](../assets/charts/engine-comparison.svg)

## Historical Phase 60 clean-commit measurements (commit `66fa604`, `dirty=False`)

Actual-dataset retrieval-only runs (`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`,
`ENABLE_SPAN_VECTORS=false`, balanced defaults, batch 128; disposable local
Qdrant/Redis, Apple M-series, reranker auto=`mps:0`). Raw per-question reports are
included as `.raw.json.gz` under
[`benchmarks/phase60-certification/`](../benchmarks/phase60-certification/README.md).
Fresh controlled BM25 baselines on the same commit/datasets are included there
(Track A vs Track B kept separate, never merged).

| Dataset | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | Returned evidence@5 (complete) | Context tokens | P50/P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LongMemEval-S full 500 | **0.9529** | **0.9925** | **0.9085** | 0.8915 | **0.6149** | 3947.9 | 78.1 / 203.8 | **101.8** |
| LoCoMo full 1,986 QA | 0.6066 (multi-hop 0.3581) | 0.6785 | 0.5631 | 0.7963 | 0.5631 | 490.5 | 47.3 / 61.7 | **256.9** |

Honest status: LongMemEval Recall@5/Recall@20/complete-evidence@5/context/ingestion
pass; complete-session@5 (0.8915 <0.92), returned-evidence@5 (0.6149 <0.90)
and P95 (203.8 >100 ms) fail. LoCoMo ingestion passes >=250; recall/multi-hop
(0.6066/0.3581 vs 0.75/0.50) and P95 (61.7 vs 50 ms) fail. Zero failed queries/
samples. Returned-evidence complete@5 improved +16.8 points over Phase 38 via
bounded multi-span excerpt packing. Phase 60 strict gate output is explicit
`threshold-not-met` (`benchmarks/phase60-certification/gates/`). Span-enabled
small diagnostic revealed context/latency regressions and remains disabled;
full span-enabled certification is pending. Controlled BM25 baseline comparison:
native HippocampAI has higher recall (LME 0.9529 vs 0.9180; LoCoMo 0.6066 vs
0.4853) but much slower P95/ingestion than in-memory sparse controls; BEIR
SciFact historical native nDCG remains below dense/hybrid controls, reported
honestly in README/charts. Task status, negative facet/weight experiments,
Phase 56/57/58 evidence and external blockers are in
[`PHASE46_60_EVIDENCE_AND_CERTIFICATION.md`](../phases/PHASE46_60_EVIDENCE_AND_CERTIFICATION.md).

## Historical Phase 38 clean-commit measurements (commit `9a8714c`)

Actual-dataset retrieval-only preliminary runs (`LLM_PROVIDER=none`,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, balanced defaults, batch
128; local disposable Qdrant/Redis, Apple M-series, reranker auto=`mps:0`).
Provenance records `dirty=False` on commit `9a8714c`; raw per-question reports
are included as `.raw.json.gz`.

| Dataset | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | Returned evidence@5 (complete) | Context tokens | P50/P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LongMemEval-S full 500 | 0.9522 | 0.9925 | 0.9085 | 0.8915 | 0.4468 | 3949.9 | 83.5 / 218.2 | 97.9 |
| LoCoMo full 1,986 QA | 0.6103 (multi-hop 0.3580) | 0.6813 | 0.5666 | 0.7957 | 0.5666 | 490.9 | 49.8 / 61.2 | 250.7 |

Honest status: LongMemEval Recall@5/Recall@20/complete-evidence@5 pass; LoCoMo
ingestion passes 250.7 rec/s; complete-session/returned-evidence, LoCoMo
recall/multi-hop, P50/P95 targets and final-run LongMemEval ingestion 97.9
(intermediate identical-ingestion run 102.2) miss in this clean run. Zero
failed queries/samples. A controlled CPU/MPS/load/gating diagnostic
(`bench/latency_breakdown.py`, artifacts under
`benchmarks/phase38-certification/latency/`) measured P95 70.1 ms with automatic
MPS, 162.6 ms with explicit CPU and unchanged tail with calibrated gating skipping
9/16 rerank calls; full-run P95 218.2 ms indicates production-scale cumulative
state/tail, not a simple MPS variance claim. Phase 38 also adds bounded linear
query parsing, Qdrant tenant-filtered child-span ANN indexing with durable
outbox/checkpoints/fencing/deletion verification, PostgreSQL atomic batch
mutations, genuine independent multi-hop/alias retrieval, evidence-aware
diversity, multi-span context packing and actual-data SciFact held-out
calibration (Brier 0.1985/ECE 0.2548, modest honest result). Span-vectors-enabled
full certification remains pending. Narrative and blockers:
[`PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md`](../phases/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md),
[`MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md`](MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md),
[`benchmarks/phase38-certification/README.md`](../benchmarks/phase38-certification/README.md).

## Historical Phase 37 clean-commit measurements (commit `f49dffe`)

Actual-dataset retrieval-only preliminary runs (`LLM_PROVIDER=none`,
`ENABLE_TELEMETRY=false`, balanced defaults, batch 128; local disposable
Qdrant/Redis, M-series CPU/MPS). Provenance records `dirty=False` on commit
`f49dffe`.

| Dataset | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | Returned evidence@5 (complete) | Context tokens | P50/P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| LongMemEval-S full 500 | 0.9501 | 0.9904 | 0.9064 | 0.8894 | 0.4447 | 3947.5 | 70.8 / 207.1 | 83.0 |
| LoCoMo full 1,986 QA | 0.6119 (multi-hop 0.3569) | 0.6809 | 0.5682 | 0.7973 | 0.5682 | 491.2 | 44.5 / 54.6 | 214.6 |

Honest status: LongMemEval Recall@5/Recall@20/complete-evidence@5 pass;
complete-session@5 and returned-evidence@5 miss their targets, P95
207.1 ms vs <=100 and ingestion 83.0
rec/s vs >=100 remain unmet in this run. LoCoMo Recall@5/multi-hop miss
0.75/0.50; P95 54.6 ms misses <=50 nominal (Phase 35 measured
48.9 ms nominal; environment variance documented); turn ingestion
214.6 rec/s passes >=200. Zero failed queries/samples. Full notes,
regional profile tradeoffs and remaining blocked suites:
[`PHASE37_CORRECTNESS_AND_RETRIEVAL_INTELLIGENCE.md`](../phases/PHASE37_CORRECTNESS_AND_RETRIEVAL_INTELLIGENCE.md),
[`MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md`](MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md),
[`benchmarks/phase37-certification/README.md`](../benchmarks/phase37-certification/README.md).

Historical Phase 26 baseline tables follow below; do not compare across
protocol/result labels or merge tracks.

## Phase 26 baseline results (historical artifacts, actual datasets)


All published runs are **adapted retrieval-only** protocols on CPU (Apple M2
Pro, 10 CPUs, 16 GB RAM, local disposable Qdrant, `LLM_PROVIDER=none`,
`BAAI/bge-small-en-v1.5`, balanced profile). They are not official
answer-accuracy leaderboards; end-to-end QA/abstention requires an answer and
judge LLM and is not claimed locally. Tracks A (controlled retrieval) and B
(native memory engine) are kept on separate boards and never merged.

### LongMemEval-S cleaned — full 500 questions

Pinned dataset file (`xiaowu0162/LongMemEval`, MIT, SHA-256
`d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`).
470 answerable questions carry retrieval evidence; 30 abstention questions are
excluded from retrieval gold-evidence metrics and reserved for QA (not measured
locally). Session-mode ingests one record per LongMemEval session (23,867
records); turn-mode is a separate adaptation board.

| Track / engine | Ingest mode | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Complete session@5 / @20 | Context tokens | P50/P95 ms | Failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |
| B native — HippocampAI | session | 0.548 | **0.927** | 0.966 | **0.991** | 0.902 | 0.896 | 0.883 / 0.983 | 0.868 / 0.977 | 31,142 | 202.0 / 264.9 | 0 |
| A controlled — BM25 sparse | session | 0.560 | **0.918** | 0.953 | **0.981** | 0.898 | 0.893 | 0.851 / 0.962 | 0.834 / 0.955 | 32,464 | 8.4 / 9.0 | 0 |
| A controlled — BM25 sparse | turn | 0.372 | 0.666 | 0.771 | 0.836 | 0.658 | 0.642 | 0.551 / 0.766 | 0.728 / 0.906 | 2,678 | 12.7 / 14.2 | 0 |

Target status: Recall@5 ≥ 90% **PASS** (0.9273); Recall@20 ≥ 97% **PASS**
(0.9908); complete multi-session coverage ≥ 90% **FAIL at @5 (0.8681) / PASS
at @20 (0.9766)**. Reports:
[engine](../benchmarks/phase26-certification/artifacts/longmemeval_full_engine/report.md),
[BM25 session](../benchmarks/phase26-certification/artifacts/longmemeval_full_bm25_session/report.md),
[BM25 turn](../benchmarks/phase26-certification/artifacts/longmemeval_full_bm25_turn/report.md).

### LoCoMo — all 10 conversations, 1,986 QA

Pinned dataset (`snap-research/locomo`, CC BY-NC 4.0; opt-in non-commercial
research use only, not committed), file SHA-256
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
1,973 items have annotated retrieval evidence; 13 items without evidence are
excluded from retrieval metrics. Official category labels are
`1=multi_hop`, `2=temporal`, `3=open_domain`, `4=single_hop`, `5=adversarial`.

| Track / engine | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Complete session@5 / @20 | Context tokens | P50/P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| B native — HippocampAI | 0.343 | 0.429 | 0.447 | 0.604 | 0.426 | 0.411 | 0.390 / 0.553 | 0.812 / 0.920 | 440 | 56.0 / 70.9 |
| A controlled — BM25 sparse | 0.273 | 0.485 | 0.564 | 0.636 | 0.395 | 0.423 | 0.454 / 0.593 | 0.763 / 0.883 | 475 | 4.4 / 5.2 |

Ingestion: HippocampAI turn-mode batch-128 `200.2 records/s` (5,882 records).
End-to-end LoCoMo answer-generation F1 is **not measured** without an answer
LLM. Reports:
[engine](../benchmarks/phase26-certification/artifacts/locomo_full_engine/report.md),
[BM25](../benchmarks/phase26-certification/artifacts/locomo_full_bm25/report.md).

### BEIR SciFact — 5,183 corpus documents, 300 test queries

Actual BEIR SciFact archive (SHA-256
`536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`), adapted
for memory-adapter ingestion/ranking; not an official BEIR submission.

| Track / engine | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Context tokens | P50/P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| A controlled — BM25 sparse | 0.525 | 0.723 | 0.785 | 0.826 | 0.633 | 0.664 | 0.700 / 0.807 | 7,909 | 171.3 / 180.0 |
| A controlled — Qdrant dense-only | 0.579 | 0.765 | 0.845 | 0.875 | 0.684 | 0.720 | 0.740 / 0.870 | 8,136 | 34.0 / 38.5 |
| A controlled — dense+BM25 hybrid | 0.577 | 0.796 | 0.843 | 0.879 | 0.686 | 0.720 | 0.773 / 0.863 | 8,048 | 241.7 / 255.6 |
| B native — HippocampAI | 0.475 | 0.739 | 0.784 | 0.839 | 0.605 | 0.646 | 0.713 / 0.820 | 8,067 | 80.3 / 192.6 |

Reports:
[BM25](../benchmarks/phase26-certification/artifacts/beir_scifact_bm25/report.md),
[dense](../benchmarks/phase26-certification/artifacts/beir_scifact_dense_qdrant/report.md),
[hybrid](../benchmarks/phase26-certification/artifacts/beir_scifact_hybrid/report.md),
[HippocampAI](../benchmarks/phase26-certification/artifacts/beir_scifact_hippocampai/report.md).

### MemoryAgentBench (integration validation only; not a scored result)

Actual conflict-resolution Parquet rows (2 rows / 10 questions / 137 context
chunks) were ingested through the real engine with zero failures
(`71.7 chunks/s`, P50/P95 24.0/144.2 ms). The dataset has no per-chunk evidence
and competency QA needs an LLM judge, so no retrieval or QA competency score is
claimed:
[smoke report](../benchmarks/phase26-certification/artifacts/memoryagentbench_conflict_smoke/report.md).

## Other suites and known blockers

Optional suite status artifacts are committed in
`docs/benchmarks/phase26-certification/optional_suite_status/`:

- MTEB, VectorDBBench, ANN-Benchmarks, SWE-bench Verified: **BLOCKED** locally
  (packages/datasets/Docker harness unavailable); no synthetic substitute is
  published.
- k6/Locust scripts exist in `bench/loadtest/`; tools were unavailable locally,
  so load-test status is **BLOCKED** pending external binaries and an isolated
  seeded API service.
- RULER loader/adaptation exists (`--dataset ruler`); no actual RULER run/score
  is claimed.
- Competitor engine packages/credentials (Mem0, LangGraph, Zep/Graphiti, Letta,
  Cognee, MemOS, Supermemory) are unavailable locally; no competitor numbers are
  fabricated. The old `comparison-results` synthetic/fixed-subset publication
  workflow is retired from publishing and removed from README/docs.

## Running actual benchmark evaluations

See [`docs/EVALUATION.md`](EVALUATION_LEGACY.md) for metrics, fairness tracks, labels,
CLI flags, and the full reproducible command block. In short:

```bash
# LongMemEval-S full retrieval-only (real engine)
python -m bench.eval.run_eval --dataset longmemeval --path /data/longmemeval_s_cleaned.json \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --ingest-batch-size 128 --result-label adapted \
  --fairness-track B_native_memory_engine --output reports/longmemeval_full

# LoCoMo full retrieval-only (real engine)
python -m bench.eval.run_eval --dataset locomo --path /data/locomo10.json \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode turn --ingest-batch-size 128 --result-label adapted \
  --fairness-track B_native_memory_engine --output reports/locomo_full

# BEIR local export (controlled baseline or native engine)
python -m bench.eval.run_beir --path /data/scifact --engine dense_qdrant \
  --split test --cutoffs 1,5,10,20 --stats-samples 1000 --result-label adapted \
  --fairness-track A_controlled_retrieval --output reports/beir_scifact

# Aggregate actual reports into JSON/CSV/Markdown dashboard and run gates
python -m bench.eval.dashboard --input reports --output reports/dashboard
python -m bench.eval.check_gates --input reports/beir_scifact.json \
  --config bench/eval/quality_gates.json --gate beir-scifact-bm25 --output reports/gate
```

Use disposable local Qdrant collections and temporary SQLite/state paths; never
point benchmark runs at production data or credentials. Every report embeds
dataset SHA-256/license/source, commit/branch/dirty state, hardware,
model/config/environment, raw per-question measurements, failure accounting and
bootstrap confidence intervals.

## Phase 58 harness correctness notes

- **Timeout isolation:** timed harness calls run on a shared bounded
  `ThreadPoolExecutor` (`BENCH_EVAL_TIMEOUT_MAX_WORKERS`, default 4) instead of
  creating a new thread pool per query. Timed-out calls return explicit timeout
  failures promptly; workers that cannot be cancelled are tracked as
  `abandoned_workers` while still occupying a slot, queued calls are cancelled,
  the pending queue is bounded, and overflow degrades explicitly rather than
  leaking unbounded threads. Provenance records `timeout_executor` counters.
- **Shared-depth ranking protocol:** the harness requests one ranking at
  `requested_k=max(cutoffs)` and computes lower-cutoff metrics by slicing that
  ranking. Reports now label this explicitly in
  `provenance.ranking_protocol="shared_depth"`,
  `provenance.ranking_protocol_details` (`protocol`, `requested_k`, `cutoffs`,
  `configured_k`, `independent_k_requests=false`), report fields and Markdown
  (`Ranking protocol`), and dashboards/CSV (`ranking_protocol`,
  `ranking_requested_k`, `ranking_cutoffs`). Lower-cutoff metrics are never
  presented as independent k-specific retrieval requests.
- **Stricter provenance and artifact gates:** `check_gates.py` rejects
  invalid/missing commit SHAs, non-finite (NaN/Infinity) or missing metrics,
  incomplete artifacts/missing results, inconsistent failure accounting,
  dataset identity mismatches, and supports opt-in exact sample/question counts,
  ranking-protocol checks, QA answer-model identity checks and actual
  token-budget coverage validation (`require_token_budgets`,
  `require_actual_tokenizer`). `quality_gates.json` enables the strict checks
  and updated LongMemEval-S targets (Recall@5 ≥ 0.95, Recall@20 ≥ 0.99,
  complete-session@5 ≥ 0.92, complete-evidence@5 ≥ 0.90,
  complete-returned-evidence@5 ≥ 0.90, zero failures) for the optional full
  official/adapted gate.
- **Nightly gate failures are explicit:** nightly and benchmark-gate workflows
  capture each `check_gates.py` exit code, write `gate_status.json` plus a
  `$GITHUB_STEP_SUMMARY` entry distinguishing `threshold-not-met` from
  `failed-quality`, always upload artifacts, and then re-exit with the gate's
  non-zero code so the job fails clearly.

## Internal profiling utilities (not published benchmarks)

`bench/runner.py` / `bench/perf_benchmark.py`, `bench/batch_ingestion_sweep.py`
and `bench/ycsb_memory.py` remain available for local engineering diagnostics
and regression investigation (latency/microbenchmarks on generated workloads).
Their generated fixtures are explicitly **synthetic/internal** and must not be
published as benchmark results or used to claim benchmark targets. Historical
Phase A–F profiling artifacts are kept only as internal engineering history;
see the notice at the top of [`docs/PHASE_A_F_EVIDENCE.md`](../phases/PHASE_A_F_EVIDENCE.md).
The CI smoke gate in `.github/workflows/benchmark-gates.yml` runs the actual
BEIR SciFact controlled baseline, not a synthetic benchmark publication.
