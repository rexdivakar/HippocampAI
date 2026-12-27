# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Fairness track:** A_controlled_retrieval
- **Commit:** 52e5c2bc59b7 (dirty=False)
- **Dataset SHA-256:** dec31c8182f3d744
- **License:** Dataset-specific BEIR upstream licenses (verify dataset card)
- **Samples:** 5183
- **Questions:** 300 (planned 300)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 53.0s

- **Ingestion:** 5183 records in 0.13s (38743.0 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.7849 | - | - |  |
| precision_at_k | 0.0870 | - | - |  |
| mrr | 0.6325 | 0.5826 | 0.6779 | 300 |
| ndcg_at_k | 0.6645 | 0.6179 | 0.7070 | 300 |
| complete_evidence_coverage_at_k | 0.7667 | - | - |  |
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
| mean_context_tokens | 7908.8600 | - | - |  |
| latency_p50_ms | 171.2536 | 170.5661 | 171.6205 | 300 |
| latency_p95_ms | 179.9751 | 177.6731 | 299.3047 | 300 |
| latency_mean_ms | 175.9695 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| recall_at_1 | 0.5248 | 0.4693 | 0.5780 | 300 |
| hit_at_1 | 0.5433 | - | - |  |
| precision_at_1 | 0.5433 | - | - |  |
| ndcg_at_1 | 0.5433 | - | - |  |
| map_at_1 | 0.5248 | - | - |  |
| complete_evidence_coverage_at_1 | 0.5133 | 0.4567 | 0.5667 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7226 | 0.6697 | 0.7712 | 300 |
| hit_at_5 | 0.7433 | - | - |  |
| precision_at_5 | 0.1560 | - | - |  |
| ndcg_at_5 | 0.6422 | - | - |  |
| map_at_5 | 0.6096 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7000 | 0.6433 | 0.7500 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.7849 | 0.7375 | 0.8288 | 300 |
| hit_at_10 | 0.8033 | - | - |  |
| precision_at_10 | 0.0870 | - | - |  |
| ndcg_at_10 | 0.6645 | - | - |  |
| map_at_10 | 0.6202 | - | - |  |
| complete_evidence_coverage_at_10 | 0.7667 | 0.7167 | 0.8133 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8259 | 0.7819 | 0.8642 | 300 |
| hit_at_20 | 0.8433 | - | - |  |
| precision_at_20 | 0.0460 | - | - |  |
| ndcg_at_20 | 0.6754 | - | - |  |
| map_at_20 | 0.6235 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8067 | 0.7600 | 0.8467 | 300 |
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
| 1 | 0.525 | 0.543 | 0.543 | 0.525 | 0.513 | - | - |
| 5 | 0.723 | 0.743 | 0.642 | 0.610 | 0.700 | - | - |
| 10 | 0.785 | 0.803 | 0.664 | 0.620 | 0.767 | - | - |
| 20 | 0.826 | 0.843 | 0.675 | 0.623 | 0.807 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.525 | 0.723 | 0.785 | 0.826 | 0.633 | 0.664 | 0.767 | - | - | - | 7908.9 | 171.3/180.0 | 300 |