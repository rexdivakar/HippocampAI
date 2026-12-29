# HippocampAI Quality Eval - longmemeval

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** f49dffe7bb49 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 349.0s

- **Ingestion:** 23867 records in 287.64s (83.0 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9753 | - | - |  |
| precision_at_k | 0.1749 | - | - |  |
| mrr | 0.9255 | 0.9069 | 0.9480 | 470 |
| ndcg_at_k | 0.9259 | 0.9103 | 0.9467 | 470 |
| complete_evidence_coverage_at_k | 0.9596 | - | - |  |
| session_recall_at_k | 0.9716 | - | - |  |
| complete_session_coverage_at_k | 0.9468 | - | - |  |
| document_recall_at_k | 0.9750 | - | - |  |
| turn_recall_at_k | 0.9753 | - | - |  |
| returned_evidence_recall_at_k | 0.5895 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.4511 | - | - |  |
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
| mean_context_tokens | 3947.4860 | - | - |  |
| latency_p50_ms | 70.8429 | 69.7328 | 71.7861 | 500 |
| latency_p95_ms | 207.1396 | 171.9613 | 222.8105 | 500 |
| latency_mean_ms | 82.8910 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 20.2400 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5846 | 0.5546 | 0.6192 | 470 |
| hit_at_1 | 0.8872 | - | - |  |
| precision_at_1 | 0.8872 | - | - |  |
| ndcg_at_1 | 0.8872 | - | - |  |
| map_at_1 | 0.5834 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3213 | 0.2830 | 0.3638 | 470 |
| session_recall_at_1 | 0.5784 | 0.5504 | 0.6078 | 470 |
| complete_session_coverage_at_1 | 0.3106 | 0.2745 | 0.3489 | 470 |
| document_recall_at_1 | 0.5834 | 0.5540 | 0.6168 | 470 |
| turn_recall_at_1 | 0.5846 | 0.5546 | 0.6192 | 470 |
| returned_evidence_recall_at_1 | 0.3748 | 0.3434 | 0.4116 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.1766 | 0.1426 | 0.2128 | 470 |
| recall_at_5 | 0.9501 | 0.9338 | 0.9629 | 470 |
| hit_at_5 | 0.9809 | - | - |  |
| precision_at_5 | 0.3353 | - | - |  |
| ndcg_at_5 | 0.9151 | - | - |  |
| map_at_5 | 0.8886 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9064 | 0.8723 | 0.9298 | 470 |
| session_recall_at_5 | 0.9445 | 0.9249 | 0.9611 | 470 |
| complete_session_coverage_at_5 | 0.8894 | 0.8596 | 0.9149 | 470 |
| document_recall_at_5 | 0.9499 | 0.9324 | 0.9627 | 470 |
| turn_recall_at_5 | 0.9501 | 0.9338 | 0.9629 | 470 |
| returned_evidence_recall_at_5 | 0.5798 | 0.5362 | 0.6137 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.4447 | 0.3936 | 0.4830 | 470 |
| recall_at_10 | 0.9753 | 0.9645 | 0.9883 | 470 |
| hit_at_10 | 0.9872 | - | - |  |
| precision_at_10 | 0.1749 | - | - |  |
| ndcg_at_10 | 0.9259 | - | - |  |
| map_at_10 | 0.8983 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9596 | 0.9426 | 0.9745 | 470 |
| session_recall_at_10 | 0.9716 | 0.9592 | 0.9852 | 470 |
| complete_session_coverage_at_10 | 0.9468 | 0.9298 | 0.9681 | 470 |
| document_recall_at_10 | 0.9750 | 0.9638 | 0.9885 | 470 |
| turn_recall_at_10 | 0.9753 | 0.9645 | 0.9883 | 470 |
| returned_evidence_recall_at_10 | 0.5895 | 0.5454 | 0.6229 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.4511 | 0.4000 | 0.4894 | 470 |
| recall_at_20 | 0.9904 | 0.9828 | 0.9993 | 470 |
| hit_at_20 | 0.9936 | - | - |  |
| precision_at_20 | 0.0891 | - | - |  |
| ndcg_at_20 | 0.9308 | - | - |  |
| map_at_20 | 0.9006 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9851 | 0.9745 | 0.9979 | 470 |
| session_recall_at_20 | 0.9897 | 0.9826 | 0.9982 | 470 |
| complete_session_coverage_at_20 | 0.9809 | 0.9660 | 0.9957 | 470 |
| document_recall_at_20 | 0.9902 | 0.9826 | 0.9993 | 470 |
| turn_recall_at_20 | 0.9904 | 0.9828 | 0.9993 | 470 |
| returned_evidence_recall_at_20 | 0.5972 | 0.5490 | 0.6308 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.4574 | 0.4064 | 0.4979 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.585 | 0.887 | 0.887 | 0.583 | 0.321 | 0.578 | 0.311 |
| 5 | 0.950 | 0.981 | 0.915 | 0.889 | 0.906 | 0.945 | 0.889 |
| 10 | 0.975 | 0.987 | 0.926 | 0.898 | 0.960 | 0.972 | 0.947 |
| 20 | 0.990 | 0.994 | 0.931 | 0.901 | 0.985 | 0.990 | 0.981 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.583 | 0.585 | 0.375 | 0.177 |
| 5 | 0.950 | 0.950 | 0.580 | 0.445 |
| 10 | 0.975 | 0.975 | 0.589 | 0.451 |
| 20 | 0.990 | 0.990 | 0.597 | 0.457 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 407.3 | 1.0 | 0.573 | 0.574 | 0.376 | 0.177 |
| 1024 | 875.1 | 2.3 | 0.843 | 0.843 | 0.536 | 0.409 |
| 2048 | 1956.5 | 5.0 | 0.948 | 0.948 | 0.579 | 0.447 |
| 4096 | 3980.4 | 10.2 | 0.976 | 0.976 | 0.589 | 0.451 |
| 8192 | 7744.5 | 19.9 | 0.990 | 0.990 | 0.597 | 0.457 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3934.1 | 72.0/224.2 | 78 |
| multi-session | 0.387 | 0.906 | 0.959 | 0.990 | 0.931 | 0.908 | 0.917 | 0.901 | - | - | 3939.1 | 67.4/192.2 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 3943.6 | 91.3/228.1 | 56 |
| single-session-preference | 0.600 | 0.967 | 1.000 | 1.000 | 0.742 | 0.806 | 1.000 | 1.000 | - | - | 4005.6 | 67.5/105.8 | 30 |
| single-session-user | 0.891 | 0.984 | 0.984 | 0.984 | 0.928 | 0.942 | 0.984 | 0.984 | - | - | 3909.3 | 61.5/179.7 | 70 |
| temporal-reasoning | 0.492 | 0.929 | 0.959 | 0.982 | 0.900 | 0.905 | 0.945 | 0.913 | - | - | 3972.3 | 73.8/207.5 | 133 |