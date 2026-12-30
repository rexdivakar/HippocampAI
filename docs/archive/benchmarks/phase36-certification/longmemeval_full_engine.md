# HippocampAI Quality Eval - longmemeval

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** ab8f7bc20861 (dirty=True)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 316.8s

- **Ingestion:** 23867 records in 270.79s (88.1 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9798 | - | - |  |
| precision_at_k | 0.1753 | - | - |  |
| mrr | 0.9287 | 0.9109 | 0.9503 | 470 |
| ndcg_at_k | 0.9299 | 0.9134 | 0.9475 | 470 |
| complete_evidence_coverage_at_k | 0.9660 | - | - |  |
| session_recall_at_k | 0.9741 | - | - |  |
| complete_session_coverage_at_k | 0.9532 | - | - |  |
| document_recall_at_k | 0.9794 | - | - |  |
| turn_recall_at_k | 0.9798 | - | - |  |
| returned_evidence_recall_at_k | 0.5943 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.4553 | - | - |  |
| returned_evidence_scored_questions | 470.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 3948.5200 | - | - |  |
| latency_p50_ms | 66.6965 | 65.7739 | 67.8803 | 500 |
| latency_p95_ms | 90.1746 | 86.7357 | 92.6978 | 500 |
| latency_mean_ms | 70.4004 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 20.0000 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5900 | 0.5579 | 0.6213 | 470 |
| hit_at_1 | 0.8915 | - | - |  |
| precision_at_1 | 0.8915 | - | - |  |
| ndcg_at_1 | 0.8915 | - | - |  |
| map_at_1 | 0.5887 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3277 | 0.2872 | 0.3681 | 470 |
| session_recall_at_1 | 0.5848 | 0.5535 | 0.6142 | 470 |
| complete_session_coverage_at_1 | 0.3170 | 0.2766 | 0.3596 | 470 |
| document_recall_at_1 | 0.5887 | 0.5566 | 0.6199 | 470 |
| turn_recall_at_1 | 0.5900 | 0.5579 | 0.6213 | 470 |
| returned_evidence_recall_at_1 | 0.3770 | 0.3439 | 0.4135 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.1787 | 0.1447 | 0.2149 | 470 |
| recall_at_5 | 0.9544 | 0.9393 | 0.9666 | 470 |
| hit_at_5 | 0.9787 | - | - |  |
| precision_at_5 | 0.3383 | - | - |  |
| ndcg_at_5 | 0.9200 | - | - |  |
| map_at_5 | 0.8948 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9149 | 0.8894 | 0.9404 | 470 |
| session_recall_at_5 | 0.9504 | 0.9325 | 0.9640 | 470 |
| complete_session_coverage_at_5 | 0.9021 | 0.8766 | 0.9277 | 470 |
| document_recall_at_5 | 0.9542 | 0.9395 | 0.9663 | 470 |
| turn_recall_at_5 | 0.9544 | 0.9393 | 0.9666 | 470 |
| returned_evidence_recall_at_5 | 0.5847 | 0.5387 | 0.6173 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.4468 | 0.3957 | 0.4830 | 470 |
| recall_at_10 | 0.9798 | 0.9678 | 0.9898 | 470 |
| hit_at_10 | 0.9915 | - | - |  |
| precision_at_10 | 0.1753 | - | - |  |
| ndcg_at_10 | 0.9299 | - | - |  |
| map_at_10 | 0.9028 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9660 | 0.9468 | 0.9809 | 470 |
| session_recall_at_10 | 0.9741 | 0.9615 | 0.9863 | 470 |
| complete_session_coverage_at_10 | 0.9532 | 0.9340 | 0.9745 | 470 |
| document_recall_at_10 | 0.9794 | 0.9677 | 0.9898 | 470 |
| turn_recall_at_10 | 0.9798 | 0.9678 | 0.9898 | 470 |
| returned_evidence_recall_at_10 | 0.5943 | 0.5468 | 0.6259 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.4553 | 0.4021 | 0.4936 | 470 |
| recall_at_20 | 0.9918 | 0.9839 | 0.9985 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0891 | - | - |  |
| ndcg_at_20 | 0.9340 | - | - |  |
| map_at_20 | 0.9046 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9851 | 0.9745 | 0.9957 | 470 |
| session_recall_at_20 | 0.9909 | 0.9837 | 0.9970 | 470 |
| complete_session_coverage_at_20 | 0.9787 | 0.9638 | 0.9915 | 470 |
| document_recall_at_20 | 0.9918 | 0.9842 | 0.9984 | 470 |
| turn_recall_at_20 | 0.9918 | 0.9839 | 0.9985 | 470 |
| returned_evidence_recall_at_20 | 0.5989 | 0.5490 | 0.6308 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.4596 | 0.4064 | 0.4979 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.590 | 0.891 | 0.891 | 0.589 | 0.328 | 0.585 | 0.317 |
| 5 | 0.954 | 0.979 | 0.920 | 0.895 | 0.915 | 0.950 | 0.902 |
| 10 | 0.980 | 0.991 | 0.930 | 0.903 | 0.966 | 0.974 | 0.953 |
| 20 | 0.992 | 0.996 | 0.934 | 0.905 | 0.985 | 0.991 | 0.979 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.589 | 0.590 | 0.377 | 0.179 |
| 5 | 0.954 | 0.954 | 0.585 | 0.447 |
| 10 | 0.979 | 0.980 | 0.594 | 0.455 |
| 20 | 0.992 | 0.992 | 0.599 | 0.460 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 408.2 | 1.0 | 0.578 | 0.579 | 0.378 | 0.179 |
| 1024 | 873.5 | 2.3 | 0.589 | 0.590 | 0.377 | 0.179 |
| 2048 | 1956.9 | 5.0 | 0.589 | 0.590 | 0.377 | 0.179 |
| 4096 | 3974.9 | 10.2 | 0.589 | 0.590 | 0.377 | 0.179 |
| 8192 | 7749.7 | 19.9 | 0.589 | 0.590 | 0.377 | 0.179 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3947.9 | 68.3/86.5 | 78 |
| multi-session | 0.383 | 0.914 | 0.960 | 0.985 | 0.923 | 0.905 | 0.926 | 0.909 | - | - | 3943.7 | 63.6/80.4 | 133 |
| single-session-assistant | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - | - | 3927.8 | 86.6/110.4 | 56 |
| single-session-preference | 0.633 | 0.967 | 1.000 | 1.000 | 0.765 | 0.823 | 1.000 | 1.000 | - | - | 3998.5 | 66.6/88.2 | 30 |
| single-session-user | 0.906 | 1.000 | 1.000 | 1.000 | 0.942 | 0.956 | 1.000 | 1.000 | - | - | 3914.7 | 59.7/70.4 | 70 |
| temporal-reasoning | 0.492 | 0.929 | 0.967 | 0.984 | 0.902 | 0.908 | 0.953 | 0.921 | - | - | 3968.9 | 69.0/83.8 | 133 |