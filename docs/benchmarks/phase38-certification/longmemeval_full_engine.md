# HippocampAI Quality Eval - longmemeval

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** 9a8714c0a939 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 312.6s

- **Ingestion:** 23867 records in 243.67s (97.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9774 | - | - |  |
| precision_at_k | 0.1751 | - | - |  |
| mrr | 0.9299 | 0.9129 | 0.9506 | 470 |
| ndcg_at_k | 0.9293 | 0.9138 | 0.9463 | 470 |
| complete_evidence_coverage_at_k | 0.9617 | - | - |  |
| session_recall_at_k | 0.9737 | - | - |  |
| complete_session_coverage_at_k | 0.9489 | - | - |  |
| document_recall_at_k | 0.9771 | - | - |  |
| turn_recall_at_k | 0.9774 | - | - |  |
| returned_evidence_recall_at_k | 0.5916 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.4532 | - | - |  |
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
| mean_context_tokens | 3949.8960 | - | - |  |
| latency_p50_ms | 83.5317 | 82.4674 | 84.8100 | 500 |
| latency_p95_ms | 218.1624 | 198.1409 | 229.7646 | 500 |
| latency_mean_ms | 98.2537 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 20.2400 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 2.0000 | - | - |  |
| recall_at_1 | 0.5900 | 0.5612 | 0.6233 | 470 |
| hit_at_1 | 0.8936 | - | - |  |
| precision_at_1 | 0.8936 | - | - |  |
| ndcg_at_1 | 0.8936 | - | - |  |
| map_at_1 | 0.5887 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3255 | 0.2872 | 0.3681 | 470 |
| session_recall_at_1 | 0.5834 | 0.5545 | 0.6144 | 470 |
| complete_session_coverage_at_1 | 0.3149 | 0.2787 | 0.3617 | 470 |
| document_recall_at_1 | 0.5887 | 0.5599 | 0.6217 | 470 |
| turn_recall_at_1 | 0.5900 | 0.5612 | 0.6233 | 470 |
| returned_evidence_recall_at_1 | 0.3759 | 0.3434 | 0.4118 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.1787 | 0.1447 | 0.2149 | 470 |
| recall_at_5 | 0.9522 | 0.9346 | 0.9641 | 470 |
| hit_at_5 | 0.9830 | - | - |  |
| precision_at_5 | 0.3357 | - | - |  |
| ndcg_at_5 | 0.9184 | - | - |  |
| map_at_5 | 0.8921 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9085 | 0.8766 | 0.9319 | 470 |
| session_recall_at_5 | 0.9466 | 0.9266 | 0.9611 | 470 |
| complete_session_coverage_at_5 | 0.8915 | 0.8617 | 0.9170 | 470 |
| document_recall_at_5 | 0.9521 | 0.9341 | 0.9644 | 470 |
| turn_recall_at_5 | 0.9522 | 0.9346 | 0.9641 | 470 |
| returned_evidence_recall_at_5 | 0.5820 | 0.5362 | 0.6137 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.4468 | 0.3936 | 0.4830 | 470 |
| recall_at_10 | 0.9774 | 0.9661 | 0.9889 | 470 |
| hit_at_10 | 0.9894 | - | - |  |
| precision_at_10 | 0.1751 | - | - |  |
| ndcg_at_10 | 0.9293 | - | - |  |
| map_at_10 | 0.9020 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9617 | 0.9447 | 0.9766 | 470 |
| session_recall_at_10 | 0.9737 | 0.9617 | 0.9852 | 470 |
| complete_session_coverage_at_10 | 0.9489 | 0.9298 | 0.9681 | 470 |
| document_recall_at_10 | 0.9771 | 0.9660 | 0.9888 | 470 |
| turn_recall_at_10 | 0.9774 | 0.9661 | 0.9889 | 470 |
| returned_evidence_recall_at_10 | 0.5916 | 0.5454 | 0.6250 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.4532 | 0.4000 | 0.4894 | 470 |
| recall_at_20 | 0.9925 | 0.9850 | 0.9993 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0893 | - | - |  |
| ndcg_at_20 | 0.9342 | - | - |  |
| map_at_20 | 0.9043 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9872 | 0.9766 | 0.9979 | 470 |
| session_recall_at_20 | 0.9918 | 0.9849 | 0.9982 | 470 |
| complete_session_coverage_at_20 | 0.9830 | 0.9702 | 0.9957 | 470 |
| document_recall_at_20 | 0.9924 | 0.9848 | 0.9993 | 470 |
| turn_recall_at_20 | 0.9925 | 0.9850 | 0.9993 | 470 |
| returned_evidence_recall_at_20 | 0.5993 | 0.5490 | 0.6308 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.4596 | 0.4064 | 0.4979 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.590 | 0.894 | 0.894 | 0.589 | 0.326 | 0.583 | 0.315 |
| 5 | 0.952 | 0.983 | 0.918 | 0.892 | 0.909 | 0.947 | 0.891 |
| 10 | 0.977 | 0.989 | 0.929 | 0.902 | 0.962 | 0.974 | 0.949 |
| 20 | 0.992 | 0.996 | 0.934 | 0.904 | 0.987 | 0.992 | 0.983 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.589 | 0.590 | 0.376 | 0.179 |
| 5 | 0.952 | 0.952 | 0.582 | 0.447 |
| 10 | 0.977 | 0.977 | 0.592 | 0.453 |
| 20 | 0.992 | 0.992 | 0.599 | 0.460 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 407.6 | 1.0 | 0.578 | 0.579 | 0.377 | 0.179 |
| 1024 | 874.0 | 2.3 | 0.844 | 0.844 | 0.536 | 0.409 |
| 2048 | 1958.1 | 5.0 | 0.952 | 0.953 | 0.582 | 0.449 |
| 4096 | 3981.7 | 10.2 | 0.978 | 0.979 | 0.592 | 0.453 |
| 8192 | 7744.5 | 19.9 | 0.992 | 0.992 | 0.599 | 0.460 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3936.1 | 85.2/245.5 | 78 |
| multi-session | 0.391 | 0.906 | 0.959 | 0.990 | 0.936 | 0.910 | 0.917 | 0.901 | - | - | 3939.6 | 78.9/203.2 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 3936.0 | 106.4/248.7 | 56 |
| single-session-preference | 0.600 | 0.967 | 1.000 | 1.000 | 0.744 | 0.808 | 1.000 | 1.000 | - | - | 4048.1 | 86.7/122.4 | 30 |
| single-session-user | 0.906 | 1.000 | 1.000 | 1.000 | 0.943 | 0.957 | 1.000 | 1.000 | - | - | 3910.1 | 73.1/184.7 | 70 |
| temporal-reasoning | 0.500 | 0.929 | 0.959 | 0.982 | 0.902 | 0.907 | 0.945 | 0.913 | - | - | 3973.0 | 84.8/218.3 | 133 |