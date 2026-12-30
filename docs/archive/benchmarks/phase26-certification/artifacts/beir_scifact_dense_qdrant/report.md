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
- **Duration:** 64.2s

- **Ingestion:** 5183 records in 53.27s (97.3 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.8452 | - | - |  |
| precision_at_k | 0.0953 | - | - |  |
| mrr | 0.6845 | 0.6411 | 0.7306 | 300 |
| ndcg_at_k | 0.7200 | 0.6813 | 0.7624 | 300 |
| complete_evidence_coverage_at_k | 0.8300 | - | - |  |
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
| mean_context_tokens | 8135.5133 | - | - |  |
| latency_p50_ms | 34.0196 | 33.7020 | 34.3115 | 300 |
| latency_p95_ms | 38.5437 | 38.0188 | 39.1494 | 300 |
| latency_mean_ms | 35.0023 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| recall_at_1 | 0.5787 | 0.5274 | 0.6320 | 300 |
| hit_at_1 | 0.6033 | - | - |  |
| precision_at_1 | 0.6033 | - | - |  |
| ndcg_at_1 | 0.6033 | - | - |  |
| map_at_1 | 0.5787 | - | - |  |
| complete_evidence_coverage_at_1 | 0.5633 | 0.5100 | 0.6167 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7653 | 0.7219 | 0.8108 | 300 |
| hit_at_5 | 0.7833 | - | - |  |
| precision_at_5 | 0.1700 | - | - |  |
| ndcg_at_5 | 0.6922 | - | - |  |
| map_at_5 | 0.6629 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7400 | 0.6933 | 0.7867 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.8452 | 0.8067 | 0.8862 | 300 |
| hit_at_10 | 0.8567 | - | - |  |
| precision_at_10 | 0.0953 | - | - |  |
| ndcg_at_10 | 0.7200 | - | - |  |
| map_at_10 | 0.6764 | - | - |  |
| complete_evidence_coverage_at_10 | 0.8300 | 0.7900 | 0.8733 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8753 | 0.8370 | 0.9120 | 300 |
| hit_at_20 | 0.8800 | - | - |  |
| precision_at_20 | 0.0497 | - | - |  |
| ndcg_at_20 | 0.7281 | - | - |  |
| map_at_20 | 0.6791 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8700 | 0.8300 | 0.9067 | 300 |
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
| 1 | 0.579 | 0.603 | 0.603 | 0.579 | 0.563 | - | - |
| 5 | 0.765 | 0.783 | 0.692 | 0.663 | 0.740 | - | - |
| 10 | 0.845 | 0.857 | 0.720 | 0.676 | 0.830 | - | - |
| 20 | 0.875 | 0.880 | 0.728 | 0.679 | 0.870 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.579 | 0.765 | 0.845 | 0.875 | 0.684 | 0.720 | 0.830 | - | - | - | 8135.5 | 34.0/38.5 | 300 |