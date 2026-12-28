# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Fairness track:** B_native_memory_engine
- **Commit:** 66fa60456ae3 (dirty=False)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 133.6s

- **Ingestion:** 5882 records in 22.90s (256.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6497 | - | - |  |
| precision_at_k | 0.0803 | - | - |  |
| mrr | 0.5448 | 0.5263 | 0.5634 | 1973 |
| ndcg_at_k | 0.5509 | 0.5333 | 0.5689 | 1973 |
| complete_evidence_coverage_at_k | 0.6026 | - | - |  |
| session_recall_at_k | 0.8933 | - | - |  |
| complete_session_coverage_at_k | 0.8520 | - | - |  |
| document_recall_at_k | 0.6497 | - | - |  |
| turn_recall_at_k | 0.6497 | - | - |  |
| returned_evidence_recall_at_k | 0.6497 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6026 | - | - |  |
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
| mean_context_tokens | 490.5337 | - | - |  |
| latency_p50_ms | 47.2720 | 47.0895 | 47.4422 | 1986 |
| latency_p95_ms | 61.6512 | 57.5858 | 68.7382 | 1986 |
| latency_mean_ms | 49.4267 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 20.8258 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4086 | 0.3874 | 0.4285 | 1973 |
| hit_at_1 | 0.4577 | - | - |  |
| precision_at_1 | 0.4577 | - | - |  |
| ndcg_at_1 | 0.4577 | - | - |  |
| map_at_1 | 0.4086 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3756 | 0.3543 | 0.3964 | 1973 |
| session_recall_at_1 | 0.6896 | 0.6695 | 0.7090 | 1973 |
| complete_session_coverage_at_1 | 0.6472 | 0.6260 | 0.6675 | 1973 |
| document_recall_at_1 | 0.4086 | 0.3874 | 0.4285 | 1973 |
| turn_recall_at_1 | 0.4086 | 0.3874 | 0.4285 | 1973 |
| returned_evidence_recall_at_1 | 0.4086 | 0.3874 | 0.4285 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3756 | 0.3543 | 0.3964 | 1973 |
| recall_at_5 | 0.6066 | 0.5864 | 0.6259 | 1973 |
| hit_at_5 | 0.6614 | - | - |  |
| precision_at_5 | 0.1466 | - | - |  |
| ndcg_at_5 | 0.5360 | - | - |  |
| map_at_5 | 0.4967 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5631 | 0.5413 | 0.5844 | 1973 |
| session_recall_at_5 | 0.8387 | 0.8243 | 0.8523 | 1973 |
| complete_session_coverage_at_5 | 0.7962 | 0.7785 | 0.8140 | 1973 |
| document_recall_at_5 | 0.6066 | 0.5864 | 0.6259 | 1973 |
| turn_recall_at_5 | 0.6066 | 0.5864 | 0.6259 | 1973 |
| returned_evidence_recall_at_5 | 0.6066 | 0.5864 | 0.6259 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5631 | 0.5413 | 0.5844 | 1973 |
| recall_at_10 | 0.6497 | 0.6295 | 0.6691 | 1973 |
| hit_at_10 | 0.7050 | - | - |  |
| precision_at_10 | 0.0803 | - | - |  |
| ndcg_at_10 | 0.5509 | - | - |  |
| map_at_10 | 0.5041 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6026 | 0.5808 | 0.6239 | 1973 |
| session_recall_at_10 | 0.8933 | 0.8807 | 0.9046 | 1973 |
| complete_session_coverage_at_10 | 0.8520 | 0.8358 | 0.8667 | 1973 |
| document_recall_at_10 | 0.6497 | 0.6295 | 0.6691 | 1973 |
| turn_recall_at_10 | 0.6497 | 0.6295 | 0.6691 | 1973 |
| returned_evidence_recall_at_10 | 0.6497 | 0.6295 | 0.6691 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6026 | 0.5808 | 0.6239 | 1973 |
| recall_at_20 | 0.6785 | 0.6588 | 0.6973 | 1973 |
| hit_at_20 | 0.7349 | - | - |  |
| precision_at_20 | 0.0427 | - | - |  |
| ndcg_at_20 | 0.5588 | - | - |  |
| map_at_20 | 0.5066 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6285 | 0.6067 | 0.6493 | 1973 |
| session_recall_at_20 | 0.9420 | 0.9325 | 0.9511 | 1973 |
| complete_session_coverage_at_20 | 0.9098 | 0.8966 | 0.9225 | 1973 |
| document_recall_at_20 | 0.6785 | 0.6588 | 0.6973 | 1973 |
| turn_recall_at_20 | 0.6785 | 0.6588 | 0.6973 | 1973 |
| returned_evidence_recall_at_20 | 0.6785 | 0.6588 | 0.6973 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6285 | 0.6067 | 0.6493 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.409 | 0.458 | 0.458 | 0.409 | 0.376 | 0.690 | 0.647 |
| 5 | 0.607 | 0.661 | 0.536 | 0.497 | 0.563 | 0.839 | 0.796 |
| 10 | 0.650 | 0.705 | 0.551 | 0.504 | 0.603 | 0.893 | 0.852 |
| 20 | 0.678 | 0.735 | 0.559 | 0.507 | 0.628 | 0.942 | 0.910 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.409 | 0.409 | 0.409 | 0.376 |
| 5 | 0.607 | 0.607 | 0.607 | 0.563 |
| 10 | 0.650 | 0.650 | 0.650 | 0.603 |
| 20 | 0.678 | 0.678 | 0.678 | 0.628 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.6 | 10.9 | 0.648 | 0.648 | 0.648 | 0.601 |
| 1024 | 885.0 | 19.4 | 0.675 | 0.675 | 0.675 | 0.625 |
| 2048 | 922.3 | 20.0 | 0.678 | 0.678 | 0.678 | 0.628 |
| 4096 | 922.3 | 20.0 | 0.678 | 0.678 | 0.678 | 0.628 |
| 8192 | 922.3 | 20.0 | 0.678 | 0.678 | 0.678 | 0.628 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.350 | 0.573 | 0.635 | 0.685 | 0.449 | 0.493 | 0.628 | 0.946 | - | - | 475.7 | 47.2/51.8 | 446 |
| multi_hop | 0.146 | 0.358 | 0.419 | 0.461 | 0.494 | 0.377 | 0.187 | 0.439 | - | - | 500.8 | 47.0/71.7 | 282 |
| open_domain | 0.154 | 0.310 | 0.351 | 0.384 | 0.285 | 0.279 | 0.281 | 0.517 | - | - | 449.8 | 48.8/74.9 | 96 |
| single_hop | 0.507 | 0.705 | 0.734 | 0.747 | 0.606 | 0.632 | 0.723 | 0.954 | - | - | 503.8 | 47.4/54.8 | 841 |
| temporal | 0.530 | 0.693 | 0.733 | 0.760 | 0.635 | 0.646 | 0.703 | 0.906 | - | - | 479.6 | 46.7/70.9 | 321 |