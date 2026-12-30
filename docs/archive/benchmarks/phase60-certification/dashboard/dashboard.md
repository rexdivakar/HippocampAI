# HippocampAI benchmark certification dashboard

Generated: 2026-12-28T05:06:58.074688+00:00

Reports keep retrieval-only and QA metrics separate. Tracks A/B/C, result labels and protocol adaptations are never merged into a single leaderboard. All values come from measured EvalReport JSON artifacts.

## Reports (separated by fairness track and label)

| Dataset | Engine | Label | Track | Ingest | Ranking | Subset | Samples/Q | Recall@1 | Recall@5 | Recall@20 | MRR | Complete evidence@5 | Complete session@5 | QA acc | Abstain acc | Tokens | P50/P95 ms | Failed q | Commit | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| longmemeval | hippocampai | adapted | B_native_memory_engine | session | shared_depth(k=20;cuts=1,5,10,20) | no | 500/500 | 0.590 | 0.953 | 0.992 | 0.930 | 0.909 | 0.891 | - | - | 3947.9 | 78.1/203.8 | 0 | 66fa60456ae3 | docs/benchmarks/phase60-certification/longmemeval_full_engine_metrics.json |
| locomo | hippocampai | adapted | B_native_memory_engine | turn | shared_depth(k=20;cuts=1,5,10,20) | no | 10/1986 | 0.409 | 0.607 | 0.678 | 0.545 | 0.563 | 0.796 | - | - | 490.5 | 47.3/61.7 | 0 | 66fa60456ae3 | docs/benchmarks/phase60-certification/locomo_full_engine_metrics.json |

## Leaderboards (never merged across tracks/labels/adaptations)

### locomo | B_native_memory_engine | adapted | turn | full | max_samples=None | max_questions=None | shared_depth | requested_k=20 | cutoffs=1,5,10,20

_Separate board per fairness track/label/adaptation and ranking protocol; never combined._ Ranking protocol: shared_depth (requested_k=20).

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.607 | 0.678 | 0.563 | 0.796 | - | 47.3/61.7 | 0 |

### longmemeval | B_native_memory_engine | adapted | session | full | max_samples=None | max_questions=None | shared_depth | requested_k=20 | cutoffs=1,5,10,20

_Separate board per fairness track/label/adaptation and ranking protocol; never combined._ Ranking protocol: shared_depth (requested_k=20).

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.953 | 0.992 | 0.909 | 0.891 | - | 78.1/203.8 | 0 |

## Target attainment (full LongMemEval official/adapted only)

| Target | Actual | Status | Evidence / reason |
| --- | --- | --- | --- |
| LongMemEval full Recall@5 >= 90% | 0.953 | PASS | Measured 0.9529 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval full Recall@20 >= 97% | 0.992 | PASS | Measured 0.9925 vs target 0.9700 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete multi-session coverage@5 >= 90% | 0.891 | FAIL | Measured 0.8915 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
| LongMemEval complete multi-session coverage@20 >= 90% | 0.983 | PASS | Measured 0.9830 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session, ranking=shared_depth@requested_k=20). |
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
