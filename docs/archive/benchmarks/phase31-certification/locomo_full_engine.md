# HippocampAI Quality Eval - locomo

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** 3d54d6d2a402 (dirty=True)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 217.9s

- **Ingestion:** 5882 records in 33.23s (177.0 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.7445 | - | - |  |
| precision_at_k | 0.0922 | - | - |  |
| mrr | 0.5975 | 0.5787 | 0.6152 | 1973 |
| ndcg_at_k | 0.6145 | 0.5966 | 0.6311 | 1973 |
| complete_evidence_coverage_at_k | 0.6954 | - | - |  |
| session_recall_at_k | 0.9104 | - | - |  |
| complete_session_coverage_at_k | 0.8662 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 1973.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 1973.0000 | - | - |  |
| total_questions | 1986.0000 | - | - |  |
| mean_context_tokens | 522.1903 | - | - |  |
| latency_p50_ms | 91.5465 | 91.1858 | 91.8412 | 1986 |
| latency_p95_ms | 103.2039 | 102.2808 | 104.0991 | 1986 |
| latency_mean_ms | 92.1818 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| recall_at_1 | 0.4388 | 0.4184 | 0.4590 | 1973 |
| hit_at_1 | 0.4927 | - | - |  |
| precision_at_1 | 0.4927 | - | - |  |
| ndcg_at_1 | 0.4927 | - | - |  |
| map_at_1 | 0.4388 | - | - |  |
| complete_evidence_coverage_at_1 | 0.4029 | 0.3822 | 0.4232 | 1973 |
| session_recall_at_1 | 0.7185 | 0.6999 | 0.7363 | 1973 |
| complete_session_coverage_at_1 | 0.6756 | 0.6553 | 0.6954 | 1973 |
| recall_at_5 | 0.6848 | 0.6650 | 0.7034 | 1973 |
| hit_at_5 | 0.7405 | - | - |  |
| precision_at_5 | 0.1650 | - | - |  |
| ndcg_at_5 | 0.5932 | - | - |  |
| map_at_5 | 0.5464 | - | - |  |
| complete_evidence_coverage_at_5 | 0.6376 | 0.6158 | 0.6579 | 1973 |
| session_recall_at_5 | 0.8665 | 0.8536 | 0.8800 | 1973 |
| complete_session_coverage_at_5 | 0.8226 | 0.8064 | 0.8388 | 1973 |
| recall_at_10 | 0.7445 | 0.7255 | 0.7615 | 1973 |
| hit_at_10 | 0.7968 | - | - |  |
| precision_at_10 | 0.0922 | - | - |  |
| ndcg_at_10 | 0.6145 | - | - |  |
| map_at_10 | 0.5573 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6954 | 0.6736 | 0.7146 | 1973 |
| session_recall_at_10 | 0.9104 | 0.8996 | 0.9217 | 1973 |
| complete_session_coverage_at_10 | 0.8662 | 0.8515 | 0.8814 | 1973 |
| recall_at_20 | 0.7793 | 0.7608 | 0.7965 | 1973 |
| hit_at_20 | 0.8317 | - | - |  |
| precision_at_20 | 0.0493 | - | - |  |
| ndcg_at_20 | 0.6246 | - | - |  |
| map_at_20 | 0.5607 | - | - |  |
| complete_evidence_coverage_at_20 | 0.7278 | 0.7065 | 0.7481 | 1973 |
| session_recall_at_20 | 0.9528 | 0.9444 | 0.9609 | 1973 |
| complete_session_coverage_at_20 | 0.9219 | 0.9103 | 0.9336 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.439 | 0.493 | 0.493 | 0.439 | 0.403 | 0.718 | 0.676 |
| 5 | 0.685 | 0.740 | 0.593 | 0.546 | 0.638 | 0.866 | 0.823 |
| 10 | 0.745 | 0.797 | 0.614 | 0.557 | 0.695 | 0.910 | 0.866 |
| 20 | 0.779 | 0.832 | 0.625 | 0.561 | 0.728 | 0.953 | 0.922 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.414 | 0.668 | 0.749 | 0.783 | 0.528 | 0.581 | 0.744 | 0.966 | - | - | 507.2 | 91.9/102.0 | 446 |
| multi_hop | 0.153 | 0.402 | 0.487 | 0.553 | 0.527 | 0.424 | 0.245 | 0.424 | - | - | 547.0 | 90.1/103.2 | 282 |
| open_domain | 0.174 | 0.364 | 0.407 | 0.455 | 0.329 | 0.320 | 0.315 | 0.562 | - | - | 480.9 | 90.9/103.3 | 96 |
| single_hop | 0.533 | 0.792 | 0.841 | 0.867 | 0.656 | 0.697 | 0.831 | 0.970 | - | - | 537.3 | 91.9/101.7 | 841 |
| temporal | 0.548 | 0.761 | 0.803 | 0.831 | 0.675 | 0.693 | 0.769 | 0.922 | - | - | 494.0 | 90.7/106.5 | 321 |