# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Fairness track:** B_native_memory_engine
- **Commit:** 66fa60456ae3 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 300.1s

- **Ingestion:** 23867 records in 234.46s (101.8 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9774 | - | - |  |
| precision_at_k | 0.1751 | - | - |  |
| mrr | 0.9299 | 0.9121 | 0.9499 | 470 |
| ndcg_at_k | 0.9292 | 0.9138 | 0.9448 | 470 |
| complete_evidence_coverage_at_k | 0.9617 | - | - |  |
| session_recall_at_k | 0.9737 | - | - |  |
| complete_session_coverage_at_k | 0.9489 | - | - |  |
| document_recall_at_k | 0.9771 | - | - |  |
| turn_recall_at_k | 0.9774 | - | - |  |
| returned_evidence_recall_at_k | 0.7306 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6340 | - | - |  |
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
| mean_context_tokens | 3947.8720 | - | - |  |
| latency_p50_ms | 78.1271 | 77.0590 | 79.3324 | 500 |
| latency_p95_ms | 203.8279 | 188.1205 | 221.9527 | 500 |
| latency_mean_ms | 92.3234 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 20.2400 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5900 | 0.5604 | 0.6208 | 470 |
| hit_at_1 | 0.8936 | - | - |  |
| precision_at_1 | 0.8936 | - | - |  |
| ndcg_at_1 | 0.8936 | - | - |  |
| map_at_1 | 0.5887 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3255 | 0.2830 | 0.3702 | 470 |
| session_recall_at_1 | 0.5834 | 0.5545 | 0.6131 | 470 |
| complete_session_coverage_at_1 | 0.3149 | 0.2723 | 0.3596 | 470 |
| document_recall_at_1 | 0.5887 | 0.5595 | 0.6198 | 470 |
| turn_recall_at_1 | 0.5900 | 0.5604 | 0.6208 | 470 |
| returned_evidence_recall_at_1 | 0.4307 | 0.3993 | 0.4639 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.1936 | 0.1596 | 0.2319 | 470 |
| recall_at_5 | 0.9529 | 0.9371 | 0.9667 | 470 |
| hit_at_5 | 0.9830 | - | - |  |
| precision_at_5 | 0.3362 | - | - |  |
| ndcg_at_5 | 0.9186 | - | - |  |
| map_at_5 | 0.8921 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9085 | 0.8809 | 0.9340 | 470 |
| session_recall_at_5 | 0.9473 | 0.9310 | 0.9622 | 470 |
| complete_session_coverage_at_5 | 0.8915 | 0.8617 | 0.9170 | 470 |
| document_recall_at_5 | 0.9528 | 0.9370 | 0.9663 | 470 |
| turn_recall_at_5 | 0.9529 | 0.9371 | 0.9667 | 470 |
| returned_evidence_recall_at_5 | 0.7167 | 0.6796 | 0.7516 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.6149 | 0.5723 | 0.6574 | 470 |
| recall_at_10 | 0.9774 | 0.9652 | 0.9880 | 470 |
| hit_at_10 | 0.9894 | - | - |  |
| precision_at_10 | 0.1751 | - | - |  |
| ndcg_at_10 | 0.9292 | - | - |  |
| map_at_10 | 0.9018 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9617 | 0.9426 | 0.9766 | 470 |
| session_recall_at_10 | 0.9737 | 0.9602 | 0.9847 | 470 |
| complete_session_coverage_at_10 | 0.9489 | 0.9277 | 0.9681 | 470 |
| document_recall_at_10 | 0.9771 | 0.9645 | 0.9878 | 470 |
| turn_recall_at_10 | 0.9774 | 0.9652 | 0.9880 | 470 |
| returned_evidence_recall_at_10 | 0.7306 | 0.6934 | 0.7638 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.6340 | 0.5894 | 0.6745 | 470 |
| recall_at_20 | 0.9925 | 0.9849 | 0.9985 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0893 | - | - |  |
| ndcg_at_20 | 0.9341 | - | - |  |
| map_at_20 | 0.9040 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9872 | 0.9766 | 0.9979 | 470 |
| session_recall_at_20 | 0.9918 | 0.9848 | 0.9973 | 470 |
| complete_session_coverage_at_20 | 0.9830 | 0.9702 | 0.9936 | 470 |
| document_recall_at_20 | 0.9924 | 0.9848 | 0.9984 | 470 |
| turn_recall_at_20 | 0.9925 | 0.9849 | 0.9985 | 470 |
| returned_evidence_recall_at_20 | 0.7353 | 0.6976 | 0.7683 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.6383 | 0.5936 | 0.6787 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.590 | 0.894 | 0.894 | 0.589 | 0.326 | 0.583 | 0.315 |
| 5 | 0.953 | 0.983 | 0.919 | 0.892 | 0.909 | 0.947 | 0.891 |
| 10 | 0.977 | 0.989 | 0.929 | 0.902 | 0.962 | 0.974 | 0.949 |
| 20 | 0.992 | 0.996 | 0.934 | 0.904 | 0.987 | 0.992 | 0.983 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.589 | 0.590 | 0.431 | 0.194 |
| 5 | 0.953 | 0.953 | 0.717 | 0.615 |
| 10 | 0.977 | 0.977 | 0.731 | 0.634 |
| 20 | 0.992 | 0.992 | 0.735 | 0.638 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 421.5 | 1.1 | 0.590 | 0.591 | 0.431 | 0.194 |
| 1024 | 888.5 | 2.3 | 0.846 | 0.846 | 0.647 | 0.540 |
| 2048 | 1959.2 | 5.0 | 0.946 | 0.946 | 0.711 | 0.611 |
| 4096 | 3981.7 | 10.2 | 0.977 | 0.977 | 0.731 | 0.634 |
| 8192 | 7727.2 | 19.9 | 0.992 | 0.992 | 0.735 | 0.638 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3870.4 | 78.3/220.4 | 78 |
| multi-session | 0.391 | 0.906 | 0.959 | 0.990 | 0.936 | 0.910 | 0.917 | 0.901 | - | - | 3957.9 | 74.5/199.4 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 4010.6 | 101.6/232.8 | 56 |
| single-session-preference | 0.600 | 0.967 | 1.000 | 1.000 | 0.744 | 0.808 | 1.000 | 1.000 | - | - | 4159.5 | 81.7/141.2 | 30 |
| single-session-user | 0.906 | 1.000 | 1.000 | 1.000 | 0.943 | 0.957 | 1.000 | 1.000 | - | - | 3831.5 | 67.5/181.3 | 70 |
| temporal-reasoning | 0.500 | 0.931 | 0.959 | 0.982 | 0.902 | 0.907 | 0.945 | 0.913 | - | - | 3970.3 | 79.5/221.7 | 133 |