# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Fairness track:** A_controlled_retrieval
- **Commit:** 52e5c2bc59b7 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 14.8s

- **Ingestion:** 246738 records in 5.44s (45377.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.7705 | - | - |  |
| precision_at_k | 0.1336 | - | - |  |
| mrr | 0.6575 | 0.6237 | 0.6939 | 470 |
| ndcg_at_k | 0.6415 | 0.6110 | 0.6722 | 470 |
| complete_evidence_coverage_at_k | 0.6915 | - | - |  |
| session_recall_at_k | 0.9057 | - | - |  |
| complete_session_coverage_at_k | 0.8298 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 2678.4280 | - | - |  |
| latency_p50_ms | 12.7453 | 12.6648 | 12.8323 | 500 |
| latency_p95_ms | 14.1620 | 13.8876 | 14.3651 | 500 |
| latency_mean_ms | 14.2511 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| recall_at_1 | 0.3720 | 0.3381 | 0.4074 | 470 |
| hit_at_1 | 0.5553 | - | - |  |
| precision_at_1 | 0.5553 | - | - |  |
| ndcg_at_1 | 0.5553 | - | - |  |
| map_at_1 | 0.3720 | - | - |  |
| complete_evidence_coverage_at_1 | 0.2128 | 0.1745 | 0.2489 | 470 |
| session_recall_at_1 | 0.5547 | 0.5223 | 0.5844 | 470 |
| complete_session_coverage_at_1 | 0.3043 | 0.2617 | 0.3468 | 470 |
| recall_at_5 | 0.6662 | 0.6308 | 0.7027 | 470 |
| hit_at_5 | 0.7915 | - | - |  |
| precision_at_5 | 0.2260 | - | - |  |
| ndcg_at_5 | 0.6007 | - | - |  |
| map_at_5 | 0.5387 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5511 | 0.5064 | 0.5957 | 470 |
| session_recall_at_5 | 0.8325 | 0.8041 | 0.8583 | 470 |
| complete_session_coverage_at_5 | 0.7277 | 0.6894 | 0.7660 | 470 |
| recall_at_10 | 0.7705 | 0.7388 | 0.8019 | 470 |
| hit_at_10 | 0.8553 | - | - |  |
| precision_at_10 | 0.1336 | - | - |  |
| ndcg_at_10 | 0.6415 | - | - |  |
| map_at_10 | 0.5623 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6915 | 0.6532 | 0.7298 | 470 |
| session_recall_at_10 | 0.9057 | 0.8844 | 0.9262 | 470 |
| complete_session_coverage_at_10 | 0.8298 | 0.7957 | 0.8638 | 470 |
| recall_at_20 | 0.8358 | 0.8077 | 0.8634 | 470 |
| hit_at_20 | 0.9128 | - | - |  |
| precision_at_20 | 0.0738 | - | - |  |
| ndcg_at_20 | 0.6620 | - | - |  |
| map_at_20 | 0.5697 | - | - |  |
| complete_evidence_coverage_at_20 | 0.7660 | 0.7298 | 0.8021 | 470 |
| session_recall_at_20 | 0.9508 | 0.9342 | 0.9662 | 470 |
| complete_session_coverage_at_20 | 0.9064 | 0.8787 | 0.9319 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.372 | 0.555 | 0.555 | 0.372 | 0.213 | 0.555 | 0.304 |
| 5 | 0.666 | 0.791 | 0.601 | 0.539 | 0.551 | 0.833 | 0.728 |
| 10 | 0.770 | 0.855 | 0.642 | 0.562 | 0.691 | 0.906 | 0.830 |
| 20 | 0.836 | 0.913 | 0.662 | 0.570 | 0.766 | 0.951 | 0.906 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.312 | 0.815 | 0.896 | 0.963 | 0.745 | 0.745 | 0.847 | 0.972 | - | - | 2524.4 | 12.6/13.7 | 78 |
| multi-session | 0.197 | 0.474 | 0.642 | 0.735 | 0.579 | 0.506 | 0.446 | 0.678 | - | - | 2823.9 | 12.6/13.8 | 133 |
| single-session-assistant | 0.714 | 0.857 | 0.911 | 0.929 | 0.789 | 0.819 | 0.911 | 1.000 | - | - | 2705.5 | 13.5/17.5 | 56 |
| single-session-preference | 0.083 | 0.283 | 0.444 | 0.556 | 0.192 | 0.248 | 0.367 | 0.800 | - | - | 1947.7 | 12.8/13.5 | 30 |
| single-session-user | 0.727 | 0.898 | 0.930 | 0.945 | 0.816 | 0.842 | 0.922 | 1.000 | - | - | 2631.7 | 12.4/13.6 | 70 |
| temporal-reasoning | 0.311 | 0.655 | 0.757 | 0.830 | 0.655 | 0.626 | 0.701 | 0.740 | - | - | 2801.3 | 12.7/13.9 | 133 |