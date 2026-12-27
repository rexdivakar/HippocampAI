# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Fairness track:** B_native_memory_engine
- **Commit:** 52e5c2bc59b7 (dirty=False)
- **Dataset SHA-256:** dec31c8182f3d744
- **License:** Dataset-specific BEIR upstream licenses (verify dataset card)
- **Samples:** 5183
- **Questions:** 300 (planned 300)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 311.4s

- **Ingestion:** 5183 records in 271.86s (19.1 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.7844 | - | - |  |
| precision_at_k | 0.0880 | - | - |  |
| mrr | 0.6053 | 0.5571 | 0.6503 | 300 |
| ndcg_at_k | 0.6458 | 0.6012 | 0.6881 | 300 |
| complete_evidence_coverage_at_k | 0.7633 | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 300.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 0.0000 | - | - |  |
| total_questions | 300.0000 | - | - |  |
| mean_context_tokens | 8067.2500 | - | - |  |
| latency_p50_ms | 80.3284 | 77.6410 | 116.4301 | 300 |
| latency_p95_ms | 192.6441 | 184.0405 | 201.7768 | 300 |
| latency_mean_ms | 117.3321 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| recall_at_1 | 0.4746 | 0.4154 | 0.5274 | 300 |
| hit_at_1 | 0.4933 | - | - |  |
| precision_at_1 | 0.4933 | - | - |  |
| ndcg_at_1 | 0.4933 | - | - |  |
| map_at_1 | 0.4746 | - | - |  |
| complete_evidence_coverage_at_1 | 0.4633 | 0.4000 | 0.5167 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7386 | 0.6901 | 0.7851 | 300 |
| hit_at_5 | 0.7600 | - | - |  |
| precision_at_5 | 0.1633 | - | - |  |
| ndcg_at_5 | 0.6297 | - | - |  |
| map_at_5 | 0.5877 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7133 | 0.6633 | 0.7633 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.7844 | 0.7392 | 0.8271 | 300 |
| hit_at_10 | 0.8033 | - | - |  |
| precision_at_10 | 0.0880 | - | - |  |
| ndcg_at_10 | 0.6458 | - | - |  |
| map_at_10 | 0.5957 | - | - |  |
| complete_evidence_coverage_at_10 | 0.7633 | 0.7133 | 0.8067 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8386 | 0.7977 | 0.8767 | 300 |
| hit_at_20 | 0.8533 | - | - |  |
| precision_at_20 | 0.0473 | - | - |  |
| ndcg_at_20 | 0.6603 | - | - |  |
| map_at_20 | 0.6003 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8200 | 0.7733 | 0.8600 | 300 |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| metric_scored_questions | 300.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.475 | 0.493 | 0.493 | 0.475 | 0.463 | - | - |
| 5 | 0.739 | 0.760 | 0.630 | 0.588 | 0.713 | - | - |
| 10 | 0.784 | 0.803 | 0.646 | 0.596 | 0.763 | - | - |
| 20 | 0.839 | 0.853 | 0.660 | 0.600 | 0.820 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.475 | 0.739 | 0.784 | 0.839 | 0.605 | 0.646 | 0.763 | - | - | - | 8067.2 | 80.3/192.6 | 300 |