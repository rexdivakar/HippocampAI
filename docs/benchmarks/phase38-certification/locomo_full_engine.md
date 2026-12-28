# HippocampAI Quality Eval - locomo

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** 9a8714c0a939 (dirty=False)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 138.8s

- **Ingestion:** 5882 records in 23.46s (250.7 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6530 | - | - |  |
| precision_at_k | 0.0806 | - | - |  |
| mrr | 0.5511 | 0.5330 | 0.5686 | 1973 |
| ndcg_at_k | 0.5563 | 0.5373 | 0.5742 | 1973 |
| complete_evidence_coverage_at_k | 0.6062 | - | - |  |
| session_recall_at_k | 0.8902 | - | - |  |
| complete_session_coverage_at_k | 0.8485 | - | - |  |
| document_recall_at_k | 0.6530 | - | - |  |
| turn_recall_at_k | 0.6530 | - | - |  |
| returned_evidence_recall_at_k | 0.6530 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6062 | - | - |  |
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
| mean_context_tokens | 490.8852 | - | - |  |
| latency_p50_ms | 49.8315 | 49.5854 | 50.0104 | 1986 |
| latency_p95_ms | 61.2221 | 58.7217 | 71.1103 | 1986 |
| latency_mean_ms | 51.8051 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 20.8258 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4158 | 0.3976 | 0.4359 | 1973 |
| hit_at_1 | 0.4653 | - | - |  |
| precision_at_1 | 0.4653 | - | - |  |
| ndcg_at_1 | 0.4653 | - | - |  |
| map_at_1 | 0.4158 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3827 | 0.3644 | 0.4019 | 1973 |
| session_recall_at_1 | 0.6953 | 0.6753 | 0.7147 | 1973 |
| complete_session_coverage_at_1 | 0.6528 | 0.6341 | 0.6731 | 1973 |
| document_recall_at_1 | 0.4158 | 0.3976 | 0.4359 | 1973 |
| turn_recall_at_1 | 0.4158 | 0.3976 | 0.4359 | 1973 |
| returned_evidence_recall_at_1 | 0.4158 | 0.3976 | 0.4359 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3827 | 0.3644 | 0.4019 | 1973 |
| recall_at_5 | 0.6103 | 0.5869 | 0.6285 | 1973 |
| hit_at_5 | 0.6650 | - | - |  |
| precision_at_5 | 0.1474 | - | - |  |
| ndcg_at_5 | 0.5416 | - | - |  |
| map_at_5 | 0.5028 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5666 | 0.5408 | 0.5884 | 1973 |
| session_recall_at_5 | 0.8392 | 0.8253 | 0.8535 | 1973 |
| complete_session_coverage_at_5 | 0.7957 | 0.7775 | 0.8135 | 1973 |
| document_recall_at_5 | 0.6103 | 0.5869 | 0.6285 | 1973 |
| turn_recall_at_5 | 0.6103 | 0.5869 | 0.6285 | 1973 |
| returned_evidence_recall_at_5 | 0.6103 | 0.5869 | 0.6285 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5666 | 0.5408 | 0.5884 | 1973 |
| recall_at_10 | 0.6530 | 0.6326 | 0.6708 | 1973 |
| hit_at_10 | 0.7081 | - | - |  |
| precision_at_10 | 0.0806 | - | - |  |
| ndcg_at_10 | 0.5563 | - | - |  |
| map_at_10 | 0.5103 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6062 | 0.5829 | 0.6254 | 1973 |
| session_recall_at_10 | 0.8902 | 0.8781 | 0.9018 | 1973 |
| complete_session_coverage_at_10 | 0.8485 | 0.8332 | 0.8642 | 1973 |
| document_recall_at_10 | 0.6530 | 0.6326 | 0.6708 | 1973 |
| turn_recall_at_10 | 0.6530 | 0.6326 | 0.6708 | 1973 |
| returned_evidence_recall_at_10 | 0.6530 | 0.6326 | 0.6708 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6062 | 0.5829 | 0.6254 | 1973 |
| recall_at_20 | 0.6813 | 0.6590 | 0.6984 | 1973 |
| hit_at_20 | 0.7375 | - | - |  |
| precision_at_20 | 0.0428 | - | - |  |
| ndcg_at_20 | 0.5642 | - | - |  |
| map_at_20 | 0.5127 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6315 | 0.6082 | 0.6523 | 1973 |
| session_recall_at_20 | 0.9412 | 0.9318 | 0.9511 | 1973 |
| complete_session_coverage_at_20 | 0.9088 | 0.8961 | 0.9214 | 1973 |
| document_recall_at_20 | 0.6813 | 0.6590 | 0.6984 | 1973 |
| turn_recall_at_20 | 0.6813 | 0.6590 | 0.6984 | 1973 |
| returned_evidence_recall_at_20 | 0.6813 | 0.6590 | 0.6984 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6315 | 0.6082 | 0.6523 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.416 | 0.465 | 0.465 | 0.416 | 0.383 | 0.695 | 0.653 |
| 5 | 0.610 | 0.665 | 0.542 | 0.503 | 0.567 | 0.839 | 0.796 |
| 10 | 0.653 | 0.708 | 0.556 | 0.510 | 0.606 | 0.890 | 0.848 |
| 20 | 0.681 | 0.737 | 0.564 | 0.513 | 0.632 | 0.941 | 0.909 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.416 | 0.416 | 0.416 | 0.383 |
| 5 | 0.610 | 0.610 | 0.610 | 0.567 |
| 10 | 0.653 | 0.653 | 0.653 | 0.606 |
| 20 | 0.681 | 0.681 | 0.681 | 0.632 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.5 | 10.9 | 0.652 | 0.652 | 0.652 | 0.605 |
| 1024 | 885.6 | 19.4 | 0.678 | 0.678 | 0.678 | 0.628 |
| 2048 | 922.9 | 20.0 | 0.681 | 0.681 | 0.681 | 0.632 |
| 4096 | 922.9 | 20.0 | 0.681 | 0.681 | 0.681 | 0.632 |
| 8192 | 922.9 | 20.0 | 0.681 | 0.681 | 0.681 | 0.632 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.361 | 0.580 | 0.639 | 0.687 | 0.459 | 0.502 | 0.632 | 0.946 | - | - | 476.0 | 49.6/54.5 | 446 |
| multi_hop | 0.150 | 0.358 | 0.417 | 0.459 | 0.497 | 0.378 | 0.187 | 0.432 | - | - | 500.0 | 49.3/73.9 | 282 |
| open_domain | 0.154 | 0.310 | 0.351 | 0.384 | 0.285 | 0.279 | 0.281 | 0.517 | - | - | 451.8 | 49.3/83.2 | 96 |
| single_hop | 0.517 | 0.711 | 0.739 | 0.753 | 0.614 | 0.639 | 0.727 | 0.950 | - | - | 504.3 | 50.1/58.2 | 841 |
| temporal | 0.530 | 0.692 | 0.734 | 0.761 | 0.635 | 0.647 | 0.706 | 0.900 | - | - | 480.1 | 49.6/73.9 | 321 |