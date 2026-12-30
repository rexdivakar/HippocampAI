# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Fairness track:** B_native_memory_engine
- **Commit:** aeeea1c16308 (dirty=False)
- **Dataset SHA-256:** 79fa87e90f040813
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 136.4s

- **Ingestion:** 5882 records in 29.38s (200.2 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.4472 | - | - |  |
| precision_at_k | 0.0552 | - | - |  |
| mrr | 0.4261 | 0.4074 | 0.4477 | 1973 |
| ndcg_at_k | 0.4107 | 0.3924 | 0.4311 | 1973 |
| complete_evidence_coverage_at_k | 0.4040 | - | - |  |
| session_recall_at_k | 0.9229 | - | - |  |
| complete_session_coverage_at_k | 0.8839 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 1973.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 1973.0000 | - | - |  |
| total_questions | 1986.0000 | - | - |  |
| mean_context_tokens | 440.0106 | - | - |  |
| latency_p50_ms | 56.0053 | 55.5397 | 56.3729 | 1986 |
| latency_p95_ms | 70.9466 | 69.6542 | 72.6006 | 1986 |
| latency_mean_ms | 53.7908 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| recall_at_1 | 0.3425 | 0.3235 | 0.3626 | 1973 |
| hit_at_1 | 0.3862 | - | - |  |
| precision_at_1 | 0.3862 | - | - |  |
| ndcg_at_1 | 0.3862 | - | - |  |
| map_at_1 | 0.3425 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3137 | 0.2945 | 0.3345 | 1973 |
| session_recall_at_1 | 0.6236 | 0.6030 | 0.6428 | 1973 |
| complete_session_coverage_at_1 | 0.5859 | 0.5641 | 0.6072 | 1973 |
| recall_at_5 | 0.4286 | 0.4083 | 0.4497 | 1973 |
| hit_at_5 | 0.4790 | - | - |  |
| precision_at_5 | 0.1034 | - | - |  |
| ndcg_at_5 | 0.4044 | - | - |  |
| map_at_5 | 0.3821 | - | - |  |
| complete_evidence_coverage_at_5 | 0.3898 | 0.3685 | 0.4116 | 1973 |
| session_recall_at_5 | 0.8576 | 0.8443 | 0.8712 | 1973 |
| complete_session_coverage_at_5 | 0.8120 | 0.7957 | 0.8287 | 1973 |
| recall_at_10 | 0.4472 | 0.4273 | 0.4689 | 1973 |
| hit_at_10 | 0.5023 | - | - |  |
| precision_at_10 | 0.0552 | - | - |  |
| ndcg_at_10 | 0.4107 | - | - |  |
| map_at_10 | 0.3853 | - | - |  |
| complete_evidence_coverage_at_10 | 0.4040 | 0.3822 | 0.4268 | 1973 |
| session_recall_at_10 | 0.9229 | 0.9126 | 0.9340 | 1973 |
| complete_session_coverage_at_10 | 0.8839 | 0.8708 | 0.8981 | 1973 |
| recall_at_20 | 0.6035 | 0.5822 | 0.6245 | 1973 |
| hit_at_20 | 0.6604 | - | - |  |
| precision_at_20 | 0.0376 | - | - |  |
| ndcg_at_20 | 0.4513 | - | - |  |
| map_at_20 | 0.3966 | - | - |  |
| complete_evidence_coverage_at_20 | 0.5530 | 0.5302 | 0.5743 | 1973 |
| session_recall_at_20 | 0.9525 | 0.9449 | 0.9609 | 1973 |
| complete_session_coverage_at_20 | 0.9199 | 0.9083 | 0.9321 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.343 | 0.386 | 0.386 | 0.343 | 0.314 | 0.624 | 0.586 |
| 5 | 0.429 | 0.479 | 0.404 | 0.382 | 0.390 | 0.858 | 0.812 |
| 10 | 0.447 | 0.502 | 0.411 | 0.385 | 0.404 | 0.923 | 0.884 |
| 20 | 0.604 | 0.660 | 0.451 | 0.397 | 0.553 | 0.953 | 0.920 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.278 | 0.360 | 0.377 | 0.586 | 0.316 | 0.329 | 0.372 | 0.966 | - | - | 429.2 | 56.1/70.2 | 446 |
| multi_hop | 0.132 | 0.263 | 0.303 | 0.387 | 0.419 | 0.295 | 0.094 | 0.504 | - | - | 447.4 | 56.8/77.6 | 282 |
| open_domain | 0.106 | 0.157 | 0.182 | 0.334 | 0.192 | 0.158 | 0.124 | 0.596 | - | - | 402.9 | 57.1/69.1 | 96 |
| single_hop | 0.417 | 0.485 | 0.495 | 0.668 | 0.460 | 0.461 | 0.481 | 0.971 | - | - | 454.1 | 55.8/68.9 | 841 |
| temporal | 0.486 | 0.597 | 0.620 | 0.722 | 0.561 | 0.562 | 0.594 | 0.950 | - | - | 422.8 | 55.3/73.5 | 321 |