# HippocampAI benchmark certification dashboard

Generated: 2026-12-28T15:28:20.204732+00:00

Reports keep retrieval-only and QA metrics separate. Evaluation classes (synthetic/smoke/diagnostic/full certification), tracks A/B/C, result labels and protocol adaptations are never merged into a single leaderboard. All values come from measured EvalReport JSON artifacts.

## Reports (separated by evaluation class, fairness track and label)

| Dataset | Engine | Label | Evaluation class | Track | Ingest | Ranking | Subset | Samples/Q | Recall@1 | Recall@5 | Recall@20 | MRR | Complete evidence@5 | Complete session@5 | QA acc | Abstain acc | Tokens | P50/P95 ms | Failed q | Commit | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| longmemeval | hippocampai | adapted | full_certification | B_native_memory_engine | session | shared_depth(k=20;cuts=1,5,10,20) | no | 500/500 | 0.588 | 0.951 | 0.991 | 0.927 | 0.909 | 0.891 | - | - | 4216.6 | 91.3/139.1 | 0 | 6965dc825d84 | docs/benchmarks/phase62-70-certification/longmemeval_full_engine_metrics.json |
| locomo | hippocampai | adapted | full_certification | B_native_memory_engine | turn | shared_depth(k=20;cuts=1,5,10,20) | no | 10/1986 | 0.415 | 0.612 | 0.689 | 0.552 | 0.568 | 0.800 | - | - | 495.7 | 56.9/75.6 | 0 | 6965dc825d84 | docs/benchmarks/phase62-70-certification/locomo_full_engine_metrics.json |
| beir | hippocampai | adapted | full_certification | B_native_memory_engine | document | shared_depth(k=20;cuts=1,5,10,20) | no | 5183/300 | 0.540 | 0.733 | 0.860 | 0.646 | 0.710 | - | - | - | 5929.5 | 149.5/207.4 | 0 | 6965dc825d84 | docs/benchmarks/phase62-70-certification/beir_scifact_hippocampai_metrics.json |

## Leaderboards (never merged across tracks/labels/adaptations)

### beir | B_native_memory_engine | adapted | full_certification | document | full | max_samples=None | max_questions=None | shared_depth | requested_k=20 | cutoffs=1,5,10,20

_Separate board per evaluation class/fairness track/label/adaptation and ranking protocol; synthetic, smoke, diagnostic and full certification results are never combined._ Ranking protocol: shared_depth (requested_k=20).

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.733 | 0.860 | 0.710 | - | - | 149.5/207.4 | 0 |

### locomo | B_native_memory_engine | adapted | full_certification | turn | full | max_samples=None | max_questions=None | shared_depth | requested_k=20 | cutoffs=1,5,10,20

_Separate board per evaluation class/fairness track/label/adaptation and ranking protocol; synthetic, smoke, diagnostic and full certification results are never combined._ Ranking protocol: shared_depth (requested_k=20).

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.612 | 0.689 | 0.568 | 0.800 | - | 56.9/75.6 | 0 |

### longmemeval | B_native_memory_engine | adapted | full_certification | session | full | max_samples=None | max_questions=None | shared_depth | requested_k=20 | cutoffs=1,5,10,20

_Separate board per evaluation class/fairness track/label/adaptation and ranking protocol; synthetic, smoke, diagnostic and full certification results are never combined._ Ranking protocol: shared_depth (requested_k=20).

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.951 | 0.991 | 0.909 | 0.891 | - | 91.3/139.1 | 0 |

## Target attainment (full LongMemEval official/adapted only)

| Target | Actual | Status | Evidence / reason |
| --- | --- | --- | --- |
| LongMemEval full Recall@5 >= 90% | 0.951 | PASS | Measured 0.9512 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval full Recall@20 >= 97% | 0.991 | PASS | Measured 0.9914 vs target 0.9700 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete multi-session coverage@5 >= 90% | 0.891 | FAIL | Measured 0.8915 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete multi-session coverage@20 >= 90% | 0.981 | PASS | Measured 0.9809 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete evidence coverage@5 >= 90% | 0.909 | PASS | Measured 0.9085 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete evidence coverage@20 >= 90% | 0.987 | PASS | Measured 0.9872 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |

## Tracked targets not measured by EvalReport artifacts

- Fast P95 <= 30 ms (dedicated profile latency artifact required)
- Balanced P95 <= 100 ms (dedicated profile latency artifact required)
- Deep P95 <= 300 ms (dedicated profile latency artifact required)
- Research P95 <= 200 ms stretch (dedicated profile latency artifact required)
- Batch ingestion >= 5x baseline and >= 100 records/s (sweep/ablation artifact required)
- >=70% fewer cross-encoder updates (ablation artifact required)
- >=50% fewer DB calls/write (instrumented artifact required)
- >=50% context-token reduction (paired context-assembly ablation required)
- Zero cross-tenant leakage / deleted-memory resurrection / protected evidence loss (security suite evidence)
