# HippocampAI Quality Eval - locomo

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** ab8f7bc20861 (dirty=True)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 142.3s

- **Ingestion:** 5882 records in 30.77s (191.1 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6281 | - | - |  |
| precision_at_k | 0.0766 | - | - |  |
| mrr | 0.5368 | 0.5181 | 0.5547 | 1973 |
| ndcg_at_k | 0.5396 | 0.5198 | 0.5562 | 1973 |
| complete_evidence_coverage_at_k | 0.5808 | - | - |  |
| session_recall_at_k | 0.8860 | - | - |  |
| complete_session_coverage_at_k | 0.8429 | - | - |  |
| document_recall_at_k | 0.6281 | - | - |  |
| turn_recall_at_k | 0.6281 | - | - |  |
| returned_evidence_recall_at_k | 0.6281 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.5808 | - | - |  |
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
| mean_context_tokens | 483.1838 | - | - |  |
| latency_p50_ms | 53.0354 | 52.5256 | 53.6387 | 1986 |
| latency_p95_ms | 81.0584 | 79.1102 | 82.8257 | 1986 |
| latency_mean_ms | 54.1678 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 20.0000 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4084 | 0.3876 | 0.4269 | 1973 |
| hit_at_1 | 0.4557 | - | - |  |
| precision_at_1 | 0.4557 | - | - |  |
| ndcg_at_1 | 0.4557 | - | - |  |
| map_at_1 | 0.4084 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3766 | 0.3558 | 0.3969 | 1973 |
| session_recall_at_1 | 0.6913 | 0.6711 | 0.7090 | 1973 |
| complete_session_coverage_at_1 | 0.6503 | 0.6290 | 0.6690 | 1973 |
| document_recall_at_1 | 0.4084 | 0.3876 | 0.4269 | 1973 |
| turn_recall_at_1 | 0.4084 | 0.3876 | 0.4269 | 1973 |
| returned_evidence_recall_at_1 | 0.4084 | 0.3876 | 0.4269 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3766 | 0.3558 | 0.3969 | 1973 |
| recall_at_5 | 0.5914 | 0.5690 | 0.6098 | 1973 |
| hit_at_5 | 0.6447 | - | - |  |
| precision_at_5 | 0.1412 | - | - |  |
| ndcg_at_5 | 0.5268 | - | - |  |
| map_at_5 | 0.4901 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5479 | 0.5215 | 0.5707 | 1973 |
| session_recall_at_5 | 0.8374 | 0.8234 | 0.8508 | 1973 |
| complete_session_coverage_at_5 | 0.7927 | 0.7750 | 0.8099 | 1973 |
| document_recall_at_5 | 0.5914 | 0.5690 | 0.6098 | 1973 |
| turn_recall_at_5 | 0.5914 | 0.5690 | 0.6098 | 1973 |
| returned_evidence_recall_at_5 | 0.5914 | 0.5690 | 0.6098 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5479 | 0.5215 | 0.5707 | 1973 |
| recall_at_10 | 0.6281 | 0.6046 | 0.6481 | 1973 |
| hit_at_10 | 0.6837 | - | - |  |
| precision_at_10 | 0.0766 | - | - |  |
| ndcg_at_10 | 0.5396 | - | - |  |
| map_at_10 | 0.4965 | - | - |  |
| complete_evidence_coverage_at_10 | 0.5808 | 0.5550 | 0.6021 | 1973 |
| session_recall_at_10 | 0.8860 | 0.8736 | 0.8989 | 1973 |
| complete_session_coverage_at_10 | 0.8429 | 0.8251 | 0.8591 | 1973 |
| document_recall_at_10 | 0.6281 | 0.6046 | 0.6481 | 1973 |
| turn_recall_at_10 | 0.6281 | 0.6046 | 0.6481 | 1973 |
| returned_evidence_recall_at_10 | 0.6281 | 0.6046 | 0.6481 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.5808 | 0.5550 | 0.6021 | 1973 |
| recall_at_20 | 0.6523 | 0.6277 | 0.6696 | 1973 |
| hit_at_20 | 0.7091 | - | - |  |
| precision_at_20 | 0.0405 | - | - |  |
| ndcg_at_20 | 0.5464 | - | - |  |
| map_at_20 | 0.4986 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6021 | 0.5763 | 0.6224 | 1973 |
| session_recall_at_20 | 0.9399 | 0.9309 | 0.9496 | 1973 |
| complete_session_coverage_at_20 | 0.9037 | 0.8905 | 0.9174 | 1973 |
| document_recall_at_20 | 0.6523 | 0.6277 | 0.6696 | 1973 |
| turn_recall_at_20 | 0.6523 | 0.6277 | 0.6696 | 1973 |
| returned_evidence_recall_at_20 | 0.6523 | 0.6277 | 0.6696 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6021 | 0.5763 | 0.6224 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.408 | 0.456 | 0.456 | 0.408 | 0.377 | 0.691 | 0.650 |
| 5 | 0.591 | 0.645 | 0.527 | 0.490 | 0.548 | 0.837 | 0.793 |
| 10 | 0.628 | 0.684 | 0.540 | 0.496 | 0.581 | 0.886 | 0.843 |
| 20 | 0.652 | 0.709 | 0.546 | 0.499 | 0.602 | 0.940 | 0.904 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.408 | 0.408 | 0.408 | 0.377 |
| 5 | 0.591 | 0.591 | 0.591 | 0.548 |
| 10 | 0.628 | 0.628 | 0.628 | 0.581 |
| 20 | 0.652 | 0.652 | 0.652 | 0.602 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.8 | 11.1 | 0.408 | 0.408 | 0.408 | 0.377 |
| 1024 | 865.3 | 19.4 | 0.408 | 0.408 | 0.408 | 0.377 |
| 2048 | 899.3 | 20.0 | 0.408 | 0.408 | 0.408 | 0.377 |
| 4096 | 899.3 | 20.0 | 0.408 | 0.408 | 0.408 | 0.377 |
| 8192 | 899.3 | 20.0 | 0.408 | 0.408 | 0.408 | 0.377 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.376 | 0.578 | 0.624 | 0.660 | 0.467 | 0.503 | 0.617 | 0.946 | - | - | 470.7 | 51.2/67.0 | 446 |
| multi_hop | 0.139 | 0.327 | 0.374 | 0.409 | 0.468 | 0.348 | 0.155 | 0.388 | - | - | 485.8 | 54.6/88.4 | 282 |
| open_domain | 0.149 | 0.301 | 0.343 | 0.377 | 0.274 | 0.272 | 0.270 | 0.506 | - | - | 440.2 | 56.3/89.1 | 96 |
| single_hop | 0.501 | 0.684 | 0.712 | 0.723 | 0.593 | 0.617 | 0.699 | 0.952 | - | - | 497.4 | 52.6/71.7 | 841 |
| temporal | 0.516 | 0.677 | 0.713 | 0.743 | 0.619 | 0.629 | 0.678 | 0.900 | - | - | 474.0 | 53.3/91.1 | 321 |