# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** db2cfe0cdebd (dirty=False)
- **Config SHA-256:** e733a5d3c1343d45bba196daacbd6d5d0830ad8d688db76f3c35ab02f70c1c0e
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **Dataset version / revision:** - / 98d7416c24c778c2fee6e6f3006e7a073259d48f
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 297.2s

- **Ingestion:** 23867 records in 236.73s (100.8 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9764 | - | - |  |
| precision_at_k | 0.1751 | - | - |  |
| mrr | 0.9280 | 0.9098 | 0.9477 | 470 |
| ndcg_at_k | 0.9282 | 0.9126 | 0.9445 | 470 |
| complete_evidence_coverage_at_k | 0.9617 | - | - |  |
| session_recall_at_k | 0.9726 | - | - |  |
| complete_session_coverage_at_k | 0.9489 | - | - |  |
| document_recall_at_k | 0.9761 | - | - |  |
| turn_recall_at_k | 0.9764 | - | - |  |
| returned_evidence_recall_at_k | 0.9630 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.9319 | - | - |  |
| returned_evidence_scored_questions | 470.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 3204.3180 | - | - |  |
| latency_p50_ms | 81.3238 | 78.4890 | 84.7449 | 500 |
| latency_p95_ms | 143.9444 | 128.5930 | 148.7580 | 500 |
| latency_p99_ms | 193.3864 | 173.0313 | 201.9523 | 500 |
| latency_mean_ms | 87.6242 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 25.0660 | - | - |  |
| mean_rerank_calls | 1.4020 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5889 | 0.5593 | 0.6194 | 470 |
| hit_at_1 | 0.8915 | - | - |  |
| precision_at_1 | 0.8915 | - | - |  |
| ndcg_at_1 | 0.8915 | - | - |  |
| map_at_1 | 0.5877 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3255 | 0.2830 | 0.3702 | 470 |
| session_recall_at_1 | 0.5834 | 0.5545 | 0.6131 | 470 |
| complete_session_coverage_at_1 | 0.3149 | 0.2723 | 0.3596 | 470 |
| document_recall_at_1 | 0.5877 | 0.5585 | 0.6189 | 470 |
| turn_recall_at_1 | 0.5889 | 0.5593 | 0.6194 | 470 |
| returned_evidence_recall_at_1 | 0.5889 | 0.5593 | 0.6194 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.3255 | 0.2830 | 0.3702 | 470 |
| recall_at_5 | 0.9533 | 0.9371 | 0.9668 | 470 |
| hit_at_5 | 0.9830 | - | - |  |
| precision_at_5 | 0.3362 | - | - |  |
| ndcg_at_5 | 0.9181 | - | - |  |
| map_at_5 | 0.8918 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9106 | 0.8830 | 0.9340 | 470 |
| session_recall_at_5 | 0.9473 | 0.9304 | 0.9616 | 470 |
| complete_session_coverage_at_5 | 0.8936 | 0.8660 | 0.9191 | 470 |
| document_recall_at_5 | 0.9531 | 0.9372 | 0.9672 | 470 |
| turn_recall_at_5 | 0.9533 | 0.9371 | 0.9668 | 470 |
| returned_evidence_recall_at_5 | 0.9513 | 0.9349 | 0.9655 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.9085 | 0.8830 | 0.9319 | 470 |
| recall_at_10 | 0.9764 | 0.9631 | 0.9873 | 470 |
| hit_at_10 | 0.9872 | - | - |  |
| precision_at_10 | 0.1751 | - | - |  |
| ndcg_at_10 | 0.9282 | - | - |  |
| map_at_10 | 0.9012 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9617 | 0.9426 | 0.9766 | 470 |
| session_recall_at_10 | 0.9726 | 0.9596 | 0.9840 | 470 |
| complete_session_coverage_at_10 | 0.9489 | 0.9277 | 0.9681 | 470 |
| document_recall_at_10 | 0.9761 | 0.9626 | 0.9872 | 470 |
| turn_recall_at_10 | 0.9764 | 0.9631 | 0.9873 | 470 |
| returned_evidence_recall_at_10 | 0.9630 | 0.9483 | 0.9761 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.9319 | 0.9085 | 0.9532 | 470 |
| recall_at_20 | 0.9935 | 0.9862 | 0.9993 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0894 | - | - |  |
| ndcg_at_20 | 0.9337 | - | - |  |
| map_at_20 | 0.9036 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9894 | 0.9787 | 0.9979 | 470 |
| session_recall_at_20 | 0.9922 | 0.9855 | 0.9975 | 470 |
| complete_session_coverage_at_20 | 0.9830 | 0.9702 | 0.9936 | 470 |
| document_recall_at_20 | 0.9934 | 0.9862 | 0.9993 | 470 |
| turn_recall_at_20 | 0.9935 | 0.9862 | 0.9993 | 470 |
| returned_evidence_recall_at_20 | 0.9763 | 0.9643 | 0.9863 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.9468 | 0.9255 | 0.9660 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.589 | 0.891 | 0.891 | 0.588 | 0.326 | 0.583 | 0.315 |
| 5 | 0.953 | 0.983 | 0.918 | 0.892 | 0.911 | 0.947 | 0.894 |
| 10 | 0.976 | 0.987 | 0.928 | 0.901 | 0.962 | 0.973 | 0.949 |
| 20 | 0.994 | 0.996 | 0.934 | 0.904 | 0.989 | 0.992 | 0.983 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.588 | 0.589 | 0.589 | 0.326 |
| 5 | 0.953 | 0.953 | 0.951 | 0.909 |
| 10 | 0.976 | 0.976 | 0.963 | 0.932 |
| 20 | 0.993 | 0.994 | 0.976 | 0.947 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 478.3 | 1.9 | 0.247 | 0.246 | 0.243 | 0.034 |
| 1024 | 991.5 | 2.5 | 0.533 | 0.536 | 0.530 | 0.274 |
| 2048 | 2014.7 | 4.9 | 0.923 | 0.922 | 0.914 | 0.851 |
| 4096 | 4035.2 | 16.3 | 0.989 | 0.989 | 0.972 | 0.943 |
| 8192 | 4571.9 | 20.0 | 0.993 | 0.994 | 0.976 | 0.947 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3159.8 | 78.6/111.5/142.3 | 78 |
| multi-session | 0.387 | 0.910 | 0.963 | 0.994 | 0.932 | 0.911 | 0.926 | 0.909 | - | - | 3138.4 | 73.8/105.1/139.4 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 3647.4 | 121.5/196.1/212.2 | 56 |
| single-session-preference | 0.600 | 0.967 | 0.967 | 1.000 | 0.733 | 0.792 | 0.967 | 0.967 | - | - | 3282.6 | 92.1/119.3/147.7 | 30 |
| single-session-user | 0.906 | 1.000 | 1.000 | 1.000 | 0.942 | 0.956 | 1.000 | 1.000 | - | - | 3103.1 | 64.5/95.6/127.4 | 70 |
| temporal-reasoning | 0.500 | 0.929 | 0.959 | 0.982 | 0.902 | 0.907 | 0.945 | 0.913 | - | - | 3145.4 | 87.5/136.8/192.2 | 133 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 2762.67 |
| CPU user/system (s) | 254.02 / 45.78 |
| CPU total (s) | 299.80 |
| Wall duration (s) | 297.22 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 58691925 |
| Retrieval context tokens | 1602159 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
