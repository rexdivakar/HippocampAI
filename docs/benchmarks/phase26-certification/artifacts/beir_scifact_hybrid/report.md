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
- **Duration:** 127.6s

- **Ingestion:** 5183 records in 52.72s (98.3 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.8428 | - | - |  |
| precision_at_k | 0.0940 | - | - |  |
| mrr | 0.6858 | 0.6397 | 0.7276 | 300 |
| ndcg_at_k | 0.7199 | 0.6785 | 0.7587 | 300 |
| complete_evidence_coverage_at_k | 0.8233 | - | - |  |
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
| mean_context_tokens | 8047.6367 | - | - |  |
| latency_p50_ms | 241.7049 | 240.7755 | 242.3840 | 300 |
| latency_p95_ms | 255.5632 | 251.5647 | 389.4002 | 300 |
| latency_mean_ms | 248.1300 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| recall_at_1 | 0.5765 | 0.5209 | 0.6269 | 300 |
| hit_at_1 | 0.5967 | - | - |  |
| precision_at_1 | 0.5967 | - | - |  |
| ndcg_at_1 | 0.5967 | - | - |  |
| map_at_1 | 0.5765 | - | - |  |
| complete_evidence_coverage_at_1 | 0.5633 | 0.5067 | 0.6167 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7961 | 0.7501 | 0.8366 | 300 |
| hit_at_5 | 0.8167 | - | - |  |
| precision_at_5 | 0.1733 | - | - |  |
| ndcg_at_5 | 0.7029 | - | - |  |
| map_at_5 | 0.6664 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7733 | 0.7233 | 0.8200 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.8428 | 0.8002 | 0.8782 | 300 |
| hit_at_10 | 0.8600 | - | - |  |
| precision_at_10 | 0.0940 | - | - |  |
| ndcg_at_10 | 0.7199 | - | - |  |
| map_at_10 | 0.6753 | - | - |  |
| complete_evidence_coverage_at_10 | 0.8233 | 0.7767 | 0.8633 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8786 | 0.8422 | 0.9117 | 300 |
| hit_at_20 | 0.8900 | - | - |  |
| precision_at_20 | 0.0495 | - | - |  |
| ndcg_at_20 | 0.7298 | - | - |  |
| map_at_20 | 0.6786 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8633 | 0.8233 | 0.9000 | 300 |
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
| 1 | 0.577 | 0.597 | 0.597 | 0.577 | 0.563 | - | - |
| 5 | 0.796 | 0.817 | 0.703 | 0.666 | 0.773 | - | - |
| 10 | 0.843 | 0.860 | 0.720 | 0.675 | 0.823 | - | - |
| 20 | 0.879 | 0.890 | 0.730 | 0.679 | 0.863 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.577 | 0.796 | 0.843 | 0.879 | 0.686 | 0.720 | 0.823 | - | - | - | 8047.6 | 241.7/255.6 | 300 |