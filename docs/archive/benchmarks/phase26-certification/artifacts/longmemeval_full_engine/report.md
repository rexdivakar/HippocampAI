# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Fairness track:** B_native_memory_engine
- **Commit:** aeeea1c16308 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 828.8s

- **Ingestion:** 23867 records in 726.57s (32.8 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9659 | - | - |  |
| precision_at_k | 0.1730 | - | - |  |
| mrr | 0.9020 | 0.8788 | 0.9235 | 470 |
| ndcg_at_k | 0.8958 | 0.8760 | 0.9142 | 470 |
| complete_evidence_coverage_at_k | 0.9426 | - | - |  |
| session_recall_at_k | 0.9635 | - | - |  |
| complete_session_coverage_at_k | 0.9277 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 31142.1280 | - | - |  |
| latency_p50_ms | 202.0027 | 197.8404 | 205.8929 | 500 |
| latency_p95_ms | 264.9399 | 251.4505 | 277.5450 | 500 |
| latency_mean_ms | 199.7355 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| recall_at_1 | 0.5482 | 0.5185 | 0.5800 | 470 |
| hit_at_1 | 0.8532 | - | - |  |
| precision_at_1 | 0.8532 | - | - |  |
| ndcg_at_1 | 0.8532 | - | - |  |
| map_at_1 | 0.5494 | - | - |  |
| complete_evidence_coverage_at_1 | 0.2894 | 0.2468 | 0.3319 | 470 |
| session_recall_at_1 | 0.5481 | 0.5187 | 0.5784 | 470 |
| complete_session_coverage_at_1 | 0.2830 | 0.2404 | 0.3277 | 470 |
| recall_at_5 | 0.9273 | 0.9061 | 0.9473 | 470 |
| hit_at_5 | 0.9638 | - | - |  |
| precision_at_5 | 0.3285 | - | - |  |
| ndcg_at_5 | 0.8810 | - | - |  |
| map_at_5 | 0.8439 | - | - |  |
| complete_evidence_coverage_at_5 | 0.8830 | 0.8532 | 0.9128 | 470 |
| session_recall_at_5 | 0.9261 | 0.9067 | 0.9453 | 470 |
| complete_session_coverage_at_5 | 0.8681 | 0.8362 | 0.9000 | 470 |
| recall_at_10 | 0.9659 | 0.9495 | 0.9798 | 470 |
| hit_at_10 | 0.9830 | - | - |  |
| precision_at_10 | 0.1730 | - | - |  |
| ndcg_at_10 | 0.8958 | - | - |  |
| map_at_10 | 0.8548 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9426 | 0.9191 | 0.9638 | 470 |
| session_recall_at_10 | 0.9635 | 0.9494 | 0.9763 | 470 |
| complete_session_coverage_at_10 | 0.9277 | 0.9043 | 0.9511 | 470 |
| recall_at_20 | 0.9908 | 0.9832 | 0.9974 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0887 | - | - |  |
| ndcg_at_20 | 0.9033 | - | - |  |
| map_at_20 | 0.8579 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9830 | 0.9702 | 0.9936 | 470 |
| session_recall_at_20 | 0.9899 | 0.9832 | 0.9963 | 470 |
| complete_session_coverage_at_20 | 0.9766 | 0.9617 | 0.9894 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.548 | 0.853 | 0.853 | 0.549 | 0.289 | 0.548 | 0.283 |
| 5 | 0.927 | 0.964 | 0.881 | 0.844 | 0.883 | 0.926 | 0.868 |
| 10 | 0.966 | 0.983 | 0.896 | 0.855 | 0.943 | 0.964 | 0.928 |
| 20 | 0.991 | 0.996 | 0.903 | 0.858 | 0.983 | 0.990 | 0.977 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.481 | 0.979 | 0.979 | 1.000 | 0.977 | 0.941 | 0.958 | 0.958 | - | - | 30978.5 | 181.9/253.9 | 78 |
| multi-session | 0.390 | 0.892 | 0.951 | 0.980 | 0.937 | 0.904 | 0.901 | 0.884 | - | - | 31510.3 | 202.7/240.1 | 133 |
| single-session-assistant | 0.911 | 1.000 | 1.000 | 1.000 | 0.952 | 0.965 | 1.000 | 1.000 | - | - | 29000.1 | 224.8/318.4 | 56 |
| single-session-preference | 0.667 | 0.900 | 0.967 | 1.000 | 0.740 | 0.793 | 0.967 | 0.967 | - | - | 33029.9 | 215.7/235.3 | 30 |
| single-session-user | 0.750 | 0.938 | 0.984 | 1.000 | 0.843 | 0.878 | 0.984 | 0.984 | - | - | 30202.0 | 156.9/221.0 | 70 |
| temporal-reasoning | 0.447 | 0.900 | 0.948 | 0.985 | 0.872 | 0.866 | 0.921 | 0.882 | - | - | 31840.8 | 207.1/257.0 | 133 |