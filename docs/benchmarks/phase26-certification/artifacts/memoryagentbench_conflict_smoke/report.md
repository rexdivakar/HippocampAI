# HippocampAI Quality Eval - memoryagentbench

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** aeeea1c16308 (dirty=False)
- **Dataset SHA-256:** 24d5c3f09ce0ce15
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 2
- **Questions:** 10 (planned 10)
- **k / cutoffs:** 10 / [1, 5, 10]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 2.6s

- **Ingestion:** 137 records in 1.91s (71.7 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | - | - | - |  |
| precision_at_k | - | - | - |  |
| mrr | - | - | - |  |
| ndcg_at_k | - | - | - |  |
| complete_evidence_coverage_at_k | - | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 0.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 0.0000 | - | - |  |
| total_questions | 10.0000 | - | - |  |
| mean_context_tokens | 3002.3000 | - | - |  |
| latency_p50_ms | 24.0468 | 20.3299 | 70.7263 | 10 |
| latency_p95_ms | 144.1926 | 43.6371 | 190.1742 | 10 |
| latency_mean_ms | 47.9418 | - | - |  |
| latency_count | 10.0000 | - | - |  |
| recall_at_1 | - | - | - |  |
| hit_at_1 | - | - | - |  |
| precision_at_1 | - | - | - |  |
| ndcg_at_1 | - | - | - |  |
| map_at_1 | - | - | - |  |
| complete_evidence_coverage_at_1 | - | - | - |  |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| recall_at_5 | - | - | - |  |
| hit_at_5 | - | - | - |  |
| precision_at_5 | - | - | - |  |
| ndcg_at_5 | - | - | - |  |
| map_at_5 | - | - | - |  |
| complete_evidence_coverage_at_5 | - | - | - |  |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| recall_at_10 | - | - | - |  |
| hit_at_10 | - | - | - |  |
| precision_at_10 | - | - | - |  |
| ndcg_at_10 | - | - | - |  |
| map_at_10 | - | - | - |  |
| complete_evidence_coverage_at_10 | - | - | - |  |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| metric_scored_questions | 0.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | - | - | - | - | - | - | - |
| 5 | - | - | - | - | - | - | - |
| 10 | - | - | - | - | - | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factconsolidation_mh_32k | - | - | - | - | - | - | - | - | - | - | 3015.8 | 22.2/75.6 | 5 |
| factconsolidation_mh_6k | - | - | - | - | - | - | - | - | - | - | 2988.8 | 31.6/162.8 | 5 |