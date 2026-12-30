# HippocampAI Quality Eval - longmemeval

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** 3d54d6d2a402 (dirty=True)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 470.2s

- **Ingestion:** 23867 records in 294.74s (81.0 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9708 | - | - |  |
| precision_at_k | 0.1749 | - | - |  |
| mrr | 0.8847 | 0.8594 | 0.9081 | 470 |
| ndcg_at_k | 0.8943 | 0.8734 | 0.9129 | 470 |
| complete_evidence_coverage_at_k | 0.9574 | - | - |  |
| session_recall_at_k | 0.9737 | - | - |  |
| complete_session_coverage_at_k | 0.9489 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 4042.9280 | - | - |  |
| latency_p50_ms | 340.6912 | 333.5870 | 350.4268 | 500 |
| latency_p95_ms | 433.4284 | 425.2180 | 445.8898 | 500 |
| latency_mean_ms | 340.9764 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| recall_at_1 | 0.5330 | 0.5025 | 0.5655 | 470 |
| hit_at_1 | 0.8277 | - | - |  |
| precision_at_1 | 0.8277 | - | - |  |
| ndcg_at_1 | 0.8277 | - | - |  |
| map_at_1 | 0.5341 | - | - |  |
| complete_evidence_coverage_at_1 | 0.2830 | 0.2404 | 0.3255 | 470 |
| session_recall_at_1 | 0.5315 | 0.5008 | 0.5629 | 470 |
| complete_session_coverage_at_1 | 0.2766 | 0.2340 | 0.3191 | 470 |
| recall_at_5 | 0.9374 | 0.9182 | 0.9550 | 470 |
| hit_at_5 | 0.9638 | - | - |  |
| precision_at_5 | 0.3345 | - | - |  |
| ndcg_at_5 | 0.8810 | - | - |  |
| map_at_5 | 0.8461 | - | - |  |
| complete_evidence_coverage_at_5 | 0.8936 | 0.8660 | 0.9213 | 470 |
| session_recall_at_5 | 0.9385 | 0.9203 | 0.9555 | 470 |
| complete_session_coverage_at_5 | 0.8830 | 0.8532 | 0.9128 | 470 |
| recall_at_10 | 0.9708 | 0.9559 | 0.9845 | 470 |
| hit_at_10 | 0.9787 | - | - |  |
| precision_at_10 | 0.1749 | - | - |  |
| ndcg_at_10 | 0.8943 | - | - |  |
| map_at_10 | 0.8564 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9574 | 0.9383 | 0.9745 | 470 |
| session_recall_at_10 | 0.9737 | 0.9615 | 0.9854 | 470 |
| complete_session_coverage_at_10 | 0.9489 | 0.9277 | 0.9681 | 470 |
| recall_at_20 | 0.9941 | 0.9883 | 0.9988 | 470 |
| hit_at_20 | 0.9979 | - | - |  |
| precision_at_20 | 0.0893 | - | - |  |
| ndcg_at_20 | 0.9011 | - | - |  |
| map_at_20 | 0.8589 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9872 | 0.9766 | 0.9957 | 470 |
| session_recall_at_20 | 0.9934 | 0.9887 | 0.9979 | 470 |
| complete_session_coverage_at_20 | 0.9830 | 0.9702 | 0.9936 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.533 | 0.828 | 0.828 | 0.534 | 0.283 | 0.531 | 0.277 |
| 5 | 0.937 | 0.964 | 0.881 | 0.846 | 0.894 | 0.939 | 0.883 |
| 10 | 0.971 | 0.979 | 0.894 | 0.856 | 0.957 | 0.974 | 0.949 |
| 20 | 0.994 | 0.998 | 0.901 | 0.859 | 0.987 | 0.993 | 0.983 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.486 | 0.993 | 0.993 | 1.000 | 0.979 | 0.976 | 0.986 | 0.986 | - | - | 4053.6 | 298.6/374.0 | 78 |
| multi-session | 0.350 | 0.909 | 0.974 | 0.988 | 0.896 | 0.883 | 0.942 | 0.926 | - | - | 4063.7 | 385.3/449.1 | 133 |
| single-session-assistant | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - | - | 3979.8 | 373.7/410.9 | 56 |
| single-session-preference | 0.433 | 0.900 | 1.000 | 1.000 | 0.620 | 0.713 | 1.000 | 1.000 | - | - | 4116.4 | 366.0/446.7 | 30 |
| single-session-user | 0.688 | 0.953 | 0.969 | 1.000 | 0.800 | 0.842 | 0.969 | 0.969 | - | - | 4012.8 | 347.3/415.4 | 70 |
| temporal-reasoning | 0.473 | 0.906 | 0.937 | 0.990 | 0.875 | 0.882 | 0.921 | 0.906 | - | - | 4041.8 | 276.7/338.0 | 133 |