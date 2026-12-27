# HippocampAI benchmark certification dashboard

Generated: 2026-12-27T13:11:12.264775+00:00

Reports keep retrieval-only and QA metrics separate. Tracks A/B/C, result labels and protocol adaptations are never merged into a single leaderboard. All values come from measured EvalReport JSON artifacts.

## Reports (separated by fairness track and label)

| Dataset | Engine | Label | Track | Ingest | Subset | Samples/Q | Recall@1 | Recall@5 | Recall@20 | MRR | Complete evidence@5 | Complete session@5 | QA acc | Abstain acc | Tokens | P50/P95 ms | Failed q | Commit | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| longmemeval | hippocampai | adapted | B_native_memory_engine | session | no | 500/500 | 0.548 | 0.927 | 0.991 | 0.902 | 0.883 | 0.868 | - | - | 31142.1 | 202.0/264.9 | 0 | aeeea1c16308 | artifacts/longmemeval_full_engine/report.json |
| longmemeval | bm25_sparse | adapted | A_controlled_retrieval | session | no | 500/500 | 0.560 | 0.918 | 0.981 | 0.898 | 0.851 | 0.834 | - | - | 32464.3 | 8.4/9.0 | 0 | 52e5c2bc59b7 | artifacts/longmemeval_full_bm25_session/report.json |
| longmemeval | bm25_sparse | adapted | A_controlled_retrieval | turn | no | 500/500 | 0.372 | 0.666 | 0.836 | 0.657 | 0.551 | 0.728 | - | - | 2678.4 | 12.7/14.2 | 0 | 52e5c2bc59b7 | artifacts/longmemeval_full_bm25_turn/report.json |
| locomo | hippocampai | adapted | B_native_memory_engine | turn | no | 10/1986 | 0.343 | 0.429 | 0.604 | 0.426 | 0.390 | 0.812 | - | - | 440.0 | 56.0/70.9 | 0 | aeeea1c16308 | artifacts/locomo_full_engine/report.json |
| locomo | bm25_sparse | adapted | A_controlled_retrieval | turn | no | 10/1986 | 0.273 | 0.485 | 0.636 | 0.395 | 0.454 | 0.763 | - | - | 474.8 | 4.4/5.2 | 0 | 52e5c2bc59b7 | artifacts/locomo_full_bm25/report.json |
| beir | bm25_sparse | adapted | A_controlled_retrieval | document | no | 5183/300 | 0.525 | 0.723 | 0.826 | 0.633 | 0.700 | - | - | - | 7908.9 | 171.3/180.0 | 0 | 52e5c2bc59b7 | artifacts/beir_scifact_bm25/report.json |
| beir | dense_qdrant | adapted | A_controlled_retrieval | document | no | 5183/300 | 0.579 | 0.765 | 0.875 | 0.684 | 0.740 | - | - | - | 8135.5 | 34.0/38.5 | 0 | 52e5c2bc59b7 | artifacts/beir_scifact_dense_qdrant/report.json |
| beir | dense_sparse_hybrid | adapted | A_controlled_retrieval | document | no | 5183/300 | 0.577 | 0.796 | 0.879 | 0.686 | 0.773 | - | - | - | 8047.6 | 241.7/255.6 | 0 | 52e5c2bc59b7 | artifacts/beir_scifact_hybrid/report.json |
| beir | hippocampai | adapted | B_native_memory_engine | document | no | 5183/300 | 0.475 | 0.739 | 0.839 | 0.605 | 0.713 | - | - | - | 8067.2 | 80.3/192.6 | 0 | 52e5c2bc59b7 | artifacts/beir_scifact_hippocampai/report.json |

## Leaderboards (never merged across tracks/labels/adaptations)

### beir | A_controlled_retrieval | adapted | document | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense_sparse_hybrid | 0.796 | 0.879 | 0.773 | - | - | 241.7/255.6 | 0 |
| dense_qdrant | 0.765 | 0.875 | 0.740 | - | - | 34.0/38.5 | 0 |
| bm25_sparse | 0.723 | 0.826 | 0.700 | - | - | 171.3/180.0 | 0 |

### beir | B_native_memory_engine | adapted | document | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.739 | 0.839 | 0.713 | - | - | 80.3/192.6 | 0 |

### locomo | A_controlled_retrieval | adapted | turn | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_sparse | 0.485 | 0.636 | 0.454 | 0.763 | - | 4.4/5.2 | 0 |

### locomo | B_native_memory_engine | adapted | turn | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.429 | 0.604 | 0.390 | 0.812 | - | 56.0/70.9 | 0 |

### longmemeval | A_controlled_retrieval | adapted | session | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_sparse | 0.918 | 0.981 | 0.851 | 0.834 | - | 8.4/9.0 | 0 |

### longmemeval | A_controlled_retrieval | adapted | turn | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_sparse | 0.666 | 0.836 | 0.551 | 0.728 | - | 12.7/14.2 | 0 |

### longmemeval | B_native_memory_engine | adapted | session | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.927 | 0.991 | 0.883 | 0.868 | - | 202.0/264.9 | 0 |

## Target attainment (full LongMemEval official/adapted only)

| Target | Actual | Status | Evidence / reason |
| --- | --- | --- | --- |
| LongMemEval full Recall@5 >= 90% | 0.927 | PASS | Measured 0.9273 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval full Recall@5 >= 90% | 0.918 | PASS | Measured 0.9180 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval full Recall@5 >= 90% | 0.666 | FAIL | Measured 0.6662 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |
| LongMemEval full Recall@20 >= 97% | 0.991 | PASS | Measured 0.9908 vs target 0.9700 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval full Recall@20 >= 97% | 0.981 | PASS | Measured 0.9809 vs target 0.9700 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval full Recall@20 >= 97% | 0.836 | FAIL | Measured 0.8358 vs target 0.9700 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |
| LongMemEval complete multi-session coverage@5 >= 90% | 0.868 | FAIL | Measured 0.8681 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval complete multi-session coverage@5 >= 90% | 0.834 | FAIL | Measured 0.8340 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval complete multi-session coverage@5 >= 90% | 0.728 | FAIL | Measured 0.7277 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |
| LongMemEval complete multi-session coverage@20 >= 90% | 0.977 | PASS | Measured 0.9766 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval complete multi-session coverage@20 >= 90% | 0.955 | PASS | Measured 0.9553 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval complete multi-session coverage@20 >= 90% | 0.906 | PASS | Measured 0.9064 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |
| LongMemEval complete evidence coverage@5 >= 90% | 0.883 | FAIL | Measured 0.8830 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval complete evidence coverage@5 >= 90% | 0.851 | FAIL | Measured 0.8511 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval complete evidence coverage@5 >= 90% | 0.551 | FAIL | Measured 0.5511 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |
| LongMemEval complete evidence coverage@20 >= 90% | 0.983 | PASS | Measured 0.9830 vs target 0.9000 (hippocampai, track=B_native_memory_engine, ingest_mode=session). |
| LongMemEval complete evidence coverage@20 >= 90% | 0.962 | PASS | Measured 0.9617 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=session). |
| LongMemEval complete evidence coverage@20 >= 90% | 0.766 | FAIL | Measured 0.7660 vs target 0.9000 (bm25_sparse, track=A_controlled_retrieval, ingest_mode=turn). |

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
