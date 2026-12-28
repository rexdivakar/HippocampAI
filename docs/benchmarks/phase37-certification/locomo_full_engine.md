# HippocampAI Quality Eval - locomo

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** f49dffe7bb49 (dirty=False)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 131.7s

- **Ingestion:** 5882 records in 27.41s (214.6 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6535 | - | - |  |
| precision_at_k | 0.0806 | - | - |  |
| mrr | 0.5510 | 0.5321 | 0.5689 | 1973 |
| ndcg_at_k | 0.5562 | 0.5364 | 0.5751 | 1973 |
| complete_evidence_coverage_at_k | 0.6057 | - | - |  |
| session_recall_at_k | 0.8921 | - | - |  |
| complete_session_coverage_at_k | 0.8495 | - | - |  |
| document_recall_at_k | 0.6535 | - | - |  |
| turn_recall_at_k | 0.6535 | - | - |  |
| returned_evidence_recall_at_k | 0.6535 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6057 | - | - |  |
| returned_evidence_scored_questions | 1973.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 1973.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 1973.0000 | - | - |  |
| total_questions | 1986.0000 | - | - |  |
| mean_context_tokens | 491.2125 | - | - |  |
| latency_p50_ms | 44.5415 | 44.4014 | 44.7579 | 1986 |
| latency_p95_ms | 54.6320 | 52.3142 | 58.5369 | 1986 |
| latency_mean_ms | 46.2014 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 20.8258 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.4152 | 0.3951 | 0.4330 | 1973 |
| hit_at_1 | 0.4653 | - | - |  |
| precision_at_1 | 0.4653 | - | - |  |
| ndcg_at_1 | 0.4653 | - | - |  |
| map_at_1 | 0.4152 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3817 | 0.3624 | 0.4004 | 1973 |
| session_recall_at_1 | 0.6939 | 0.6748 | 0.7127 | 1973 |
| complete_session_coverage_at_1 | 0.6513 | 0.6305 | 0.6711 | 1973 |
| document_recall_at_1 | 0.4152 | 0.3951 | 0.4330 | 1973 |
| turn_recall_at_1 | 0.4152 | 0.3951 | 0.4330 | 1973 |
| returned_evidence_recall_at_1 | 0.4152 | 0.3951 | 0.4330 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3817 | 0.3624 | 0.4004 | 1973 |
| recall_at_5 | 0.6119 | 0.5897 | 0.6320 | 1973 |
| hit_at_5 | 0.6670 | - | - |  |
| precision_at_5 | 0.1476 | - | - |  |
| ndcg_at_5 | 0.5418 | - | - |  |
| map_at_5 | 0.5026 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5682 | 0.5418 | 0.5895 | 1973 |
| session_recall_at_5 | 0.8403 | 0.8275 | 0.8543 | 1973 |
| complete_session_coverage_at_5 | 0.7973 | 0.7790 | 0.8145 | 1973 |
| document_recall_at_5 | 0.6119 | 0.5897 | 0.6320 | 1973 |
| turn_recall_at_5 | 0.6119 | 0.5897 | 0.6320 | 1973 |
| returned_evidence_recall_at_5 | 0.6119 | 0.5897 | 0.6320 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5682 | 0.5418 | 0.5895 | 1973 |
| recall_at_10 | 0.6535 | 0.6316 | 0.6719 | 1973 |
| hit_at_10 | 0.7091 | - | - |  |
| precision_at_10 | 0.0806 | - | - |  |
| ndcg_at_10 | 0.5562 | - | - |  |
| map_at_10 | 0.5099 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6057 | 0.5808 | 0.6270 | 1973 |
| session_recall_at_10 | 0.8921 | 0.8807 | 0.9028 | 1973 |
| complete_session_coverage_at_10 | 0.8495 | 0.8327 | 0.8652 | 1973 |
| document_recall_at_10 | 0.6535 | 0.6316 | 0.6719 | 1973 |
| turn_recall_at_10 | 0.6535 | 0.6316 | 0.6719 | 1973 |
| returned_evidence_recall_at_10 | 0.6535 | 0.6316 | 0.6719 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6057 | 0.5808 | 0.6270 | 1973 |
| recall_at_20 | 0.6809 | 0.6586 | 0.6976 | 1973 |
| hit_at_20 | 0.7375 | - | - |  |
| precision_at_20 | 0.0428 | - | - |  |
| ndcg_at_20 | 0.5639 | - | - |  |
| map_at_20 | 0.5122 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6305 | 0.6067 | 0.6503 | 1973 |
| session_recall_at_20 | 0.9417 | 0.9324 | 0.9514 | 1973 |
| complete_session_coverage_at_20 | 0.9093 | 0.8971 | 0.9225 | 1973 |
| document_recall_at_20 | 0.6809 | 0.6586 | 0.6976 | 1973 |
| turn_recall_at_20 | 0.6809 | 0.6586 | 0.6976 | 1973 |
| returned_evidence_recall_at_20 | 0.6809 | 0.6586 | 0.6976 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6305 | 0.6067 | 0.6503 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.415 | 0.465 | 0.465 | 0.415 | 0.382 | 0.694 | 0.651 |
| 5 | 0.612 | 0.667 | 0.542 | 0.503 | 0.568 | 0.840 | 0.797 |
| 10 | 0.654 | 0.709 | 0.556 | 0.510 | 0.606 | 0.892 | 0.849 |
| 20 | 0.681 | 0.737 | 0.564 | 0.512 | 0.631 | 0.942 | 0.909 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.415 | 0.415 | 0.415 | 0.382 |
| 5 | 0.612 | 0.612 | 0.612 | 0.568 |
| 10 | 0.654 | 0.654 | 0.654 | 0.606 |
| 20 | 0.681 | 0.681 | 0.681 | 0.631 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.5 | 10.9 | 0.652 | 0.652 | 0.652 | 0.605 |
| 1024 | 885.5 | 19.4 | 0.677 | 0.677 | 0.677 | 0.627 |
| 2048 | 922.8 | 20.0 | 0.681 | 0.681 | 0.681 | 0.631 |
| 4096 | 922.8 | 20.0 | 0.681 | 0.681 | 0.681 | 0.631 |
| 8192 | 922.8 | 20.0 | 0.681 | 0.681 | 0.681 | 0.631 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.369 | 0.590 | 0.642 | 0.686 | 0.466 | 0.508 | 0.637 | 0.944 | - | - | 477.0 | 44.5/49.0 | 446 |
| multi_hop | 0.147 | 0.357 | 0.417 | 0.460 | 0.496 | 0.378 | 0.183 | 0.432 | - | - | 499.7 | 44.3/67.0 | 282 |
| open_domain | 0.149 | 0.310 | 0.351 | 0.384 | 0.277 | 0.275 | 0.281 | 0.517 | - | - | 452.3 | 44.7/60.6 | 96 |
| single_hop | 0.515 | 0.707 | 0.738 | 0.751 | 0.613 | 0.638 | 0.725 | 0.952 | - | - | 504.6 | 44.8/53.4 | 841 |
| temporal | 0.524 | 0.698 | 0.736 | 0.763 | 0.631 | 0.644 | 0.706 | 0.903 | - | - | 480.1 | 44.1/63.9 | 321 |