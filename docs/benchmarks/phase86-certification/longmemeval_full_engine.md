# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Evaluation class:** full_certification
- **Fairness track:** B_native_memory_engine
- **Commit:** f2def73a72b8 (dirty=False)
- **Config SHA-256:** afa14b2f43a2bcd87a74a7ab8b99b438a4ab1a24d9c9211afdc7dfbc545a2b28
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
- **Duration:** 383.8s

- **Ingestion:** 23867 records in 316.91s (75.3 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9743 | - | - |  |
| precision_at_k | 0.1749 | - | - |  |
| mrr | 0.9259 | 0.9075 | 0.9465 | 470 |
| ndcg_at_k | 0.9262 | 0.9098 | 0.9432 | 470 |
| complete_evidence_coverage_at_k | 0.9596 | - | - |  |
| session_recall_at_k | 0.9705 | - | - |  |
| complete_session_coverage_at_k | 0.9468 | - | - |  |
| document_recall_at_k | 0.9739 | - | - |  |
| turn_recall_at_k | 0.9743 | - | - |  |
| returned_evidence_recall_at_k | 0.9609 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.9298 | - | - |  |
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
| mean_context_tokens | 3205.3780 | - | - |  |
| latency_p50_ms | 96.4379 | 93.4830 | 98.5475 | 500 |
| latency_p95_ms | 153.7404 | 146.1012 | 190.2752 | 500 |
| latency_p99_ms | 222.7556 | 207.7745 | 233.4034 | 500 |
| latency_mean_ms | 103.4375 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 25.0660 | - | - |  |
| mean_rerank_calls | 1.4020 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5868 | 0.5570 | 0.6169 | 470 |
| hit_at_1 | 0.8894 | - | - |  |
| precision_at_1 | 0.8894 | - | - |  |
| ndcg_at_1 | 0.8894 | - | - |  |
| map_at_1 | 0.5855 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3234 | 0.2809 | 0.3681 | 470 |
| session_recall_at_1 | 0.5813 | 0.5515 | 0.6105 | 470 |
| complete_session_coverage_at_1 | 0.3128 | 0.2702 | 0.3553 | 470 |
| document_recall_at_1 | 0.5855 | 0.5556 | 0.6155 | 470 |
| turn_recall_at_1 | 0.5868 | 0.5570 | 0.6169 | 470 |
| returned_evidence_recall_at_1 | 0.5868 | 0.5570 | 0.6169 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.3234 | 0.2809 | 0.3681 | 470 |
| recall_at_5 | 0.9512 | 0.9346 | 0.9653 | 470 |
| hit_at_5 | 0.9809 | - | - |  |
| precision_at_5 | 0.3357 | - | - |  |
| ndcg_at_5 | 0.9160 | - | - |  |
| map_at_5 | 0.8898 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9085 | 0.8809 | 0.9340 | 470 |
| session_recall_at_5 | 0.9451 | 0.9274 | 0.9605 | 470 |
| complete_session_coverage_at_5 | 0.8915 | 0.8617 | 0.9191 | 470 |
| document_recall_at_5 | 0.9510 | 0.9348 | 0.9655 | 470 |
| turn_recall_at_5 | 0.9512 | 0.9346 | 0.9653 | 470 |
| returned_evidence_recall_at_5 | 0.9491 | 0.9318 | 0.9638 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.9064 | 0.8809 | 0.9319 | 470 |
| recall_at_10 | 0.9743 | 0.9600 | 0.9862 | 470 |
| hit_at_10 | 0.9851 | - | - |  |
| precision_at_10 | 0.1749 | - | - |  |
| ndcg_at_10 | 0.9262 | - | - |  |
| map_at_10 | 0.8992 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9596 | 0.9404 | 0.9766 | 470 |
| session_recall_at_10 | 0.9705 | 0.9561 | 0.9826 | 470 |
| complete_session_coverage_at_10 | 0.9468 | 0.9255 | 0.9660 | 470 |
| document_recall_at_10 | 0.9739 | 0.9596 | 0.9856 | 470 |
| turn_recall_at_10 | 0.9743 | 0.9600 | 0.9862 | 470 |
| returned_evidence_recall_at_10 | 0.9609 | 0.9450 | 0.9751 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.9298 | 0.9043 | 0.9511 | 470 |
| recall_at_20 | 0.9914 | 0.9833 | 0.9982 | 470 |
| hit_at_20 | 0.9936 | - | - |  |
| precision_at_20 | 0.0893 | - | - |  |
| ndcg_at_20 | 0.9317 | - | - |  |
| map_at_20 | 0.9017 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9872 | 0.9745 | 0.9979 | 470 |
| session_recall_at_20 | 0.9901 | 0.9823 | 0.9970 | 470 |
| complete_session_coverage_at_20 | 0.9809 | 0.9681 | 0.9936 | 470 |
| document_recall_at_20 | 0.9913 | 0.9833 | 0.9982 | 470 |
| turn_recall_at_20 | 0.9914 | 0.9833 | 0.9982 | 470 |
| returned_evidence_recall_at_20 | 0.9742 | 0.9619 | 0.9851 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.9447 | 0.9234 | 0.9638 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.587 | 0.889 | 0.889 | 0.586 | 0.323 | 0.581 | 0.313 |
| 5 | 0.951 | 0.981 | 0.916 | 0.890 | 0.909 | 0.945 | 0.891 |
| 10 | 0.974 | 0.985 | 0.926 | 0.899 | 0.960 | 0.970 | 0.947 |
| 20 | 0.991 | 0.994 | 0.932 | 0.902 | 0.987 | 0.990 | 0.981 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.586 | 0.587 | 0.587 | 0.323 |
| 5 | 0.951 | 0.951 | 0.949 | 0.906 |
| 10 | 0.974 | 0.974 | 0.961 | 0.930 |
| 20 | 0.991 | 0.991 | 0.974 | 0.945 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 478.5 | 1.9 | 0.248 | 0.247 | 0.244 | 0.034 |
| 1024 | 991.7 | 2.5 | 0.532 | 0.534 | 0.528 | 0.272 |
| 2048 | 2014.8 | 4.9 | 0.920 | 0.920 | 0.912 | 0.849 |
| 4096 | 4034.8 | 16.3 | 0.987 | 0.987 | 0.970 | 0.940 |
| 8192 | 4572.7 | 20.0 | 0.991 | 0.991 | 0.974 | 0.945 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 3158.8 | 95.4/128.9/249.1 | 78 |
| multi-session | 0.387 | 0.910 | 0.963 | 0.994 | 0.932 | 0.911 | 0.926 | 0.909 | - | - | 3139.2 | 88.8/121.9/160.5 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 3647.1 | 140.5/219.4/232.9 | 56 |
| single-session-preference | 0.600 | 0.967 | 0.967 | 1.000 | 0.733 | 0.792 | 0.967 | 0.967 | - | - | 3282.6 | 109.2/142.4/180.9 | 30 |
| single-session-user | 0.891 | 0.984 | 0.984 | 0.984 | 0.926 | 0.941 | 0.984 | 0.984 | - | - | 3105.7 | 74.9/104.9/143.9 | 70 |
| temporal-reasoning | 0.500 | 0.929 | 0.959 | 0.982 | 0.902 | 0.907 | 0.945 | 0.913 | - | - | 3147.9 | 101.8/138.5/206.2 | 133 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 2753.89 |
| CPU user/system (s) | 234.83 / 40.95 |
| CPU total (s) | 275.78 |
| Wall duration (s) | 383.85 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 58691925 |
| Retrieval context tokens | 1602689 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
