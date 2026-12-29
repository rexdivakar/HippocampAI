# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** A_controlled_retrieval
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** b270c8c78634de63042644d1f87b2f226d6bd17b598c261a5fb3507b7cb83fae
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
- **Duration:** 12.6s

- **Ingestion:** 23867 records in 4.30s (5551.5 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9533 | - | - |  |
| precision_at_k | 0.1694 | - | - |  |
| mrr | 0.8975 | 0.8760 | 0.9209 | 470 |
| ndcg_at_k | 0.8928 | 0.8735 | 0.9125 | 470 |
| complete_evidence_coverage_at_k | 0.9213 | - | - |  |
| session_recall_at_k | 0.9493 | - | - |  |
| complete_session_coverage_at_k | 0.9043 | - | - |  |
| document_recall_at_k | 0.9528 | - | - |  |
| turn_recall_at_k | 0.9533 | - | - |  |
| returned_evidence_recall_at_k | 0.9533 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.9213 | - | - |  |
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
| mean_context_tokens | 32464.2860 | - | - |  |
| latency_p50_ms | 8.4624 | 8.4287 | 8.4983 | 500 |
| latency_p95_ms | 9.1619 | 9.0782 | 9.2272 | 500 |
| latency_p99_ms | 10.5139 | 9.3382 | 25.8760 | 500 |
| latency_mean_ms | 8.6062 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.5602 | 0.5308 | 0.5915 | 470 |
| hit_at_1 | 0.8532 | - | - |  |
| precision_at_1 | 0.8532 | - | - |  |
| ndcg_at_1 | 0.8532 | - | - |  |
| map_at_1 | 0.5614 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3106 | 0.2681 | 0.3532 | 470 |
| session_recall_at_1 | 0.5583 | 0.5281 | 0.5883 | 470 |
| complete_session_coverage_at_1 | 0.3021 | 0.2596 | 0.3447 | 470 |
| document_recall_at_1 | 0.5614 | 0.5320 | 0.5923 | 470 |
| turn_recall_at_1 | 0.5602 | 0.5308 | 0.5915 | 470 |
| returned_evidence_recall_at_1 | 0.5602 | 0.5308 | 0.5915 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.3106 | 0.2681 | 0.3532 | 470 |
| recall_at_5 | 0.9180 | 0.8978 | 0.9381 | 470 |
| hit_at_5 | 0.9617 | - | - |  |
| precision_at_5 | 0.3209 | - | - |  |
| ndcg_at_5 | 0.8781 | - | - |  |
| map_at_5 | 0.8453 | - | - |  |
| complete_evidence_coverage_at_5 | 0.8511 | 0.8191 | 0.8830 | 470 |
| session_recall_at_5 | 0.9155 | 0.8961 | 0.9345 | 470 |
| complete_session_coverage_at_5 | 0.8340 | 0.8000 | 0.8681 | 470 |
| document_recall_at_5 | 0.9169 | 0.8964 | 0.9370 | 470 |
| turn_recall_at_5 | 0.9180 | 0.8978 | 0.9381 | 470 |
| returned_evidence_recall_at_5 | 0.9180 | 0.8978 | 0.9381 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.8511 | 0.8191 | 0.8830 | 470 |
| recall_at_10 | 0.9533 | 0.9366 | 0.9684 | 470 |
| hit_at_10 | 0.9766 | - | - |  |
| precision_at_10 | 0.1694 | - | - |  |
| ndcg_at_10 | 0.8928 | - | - |  |
| map_at_10 | 0.8565 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9213 | 0.8957 | 0.9447 | 470 |
| session_recall_at_10 | 0.9493 | 0.9326 | 0.9642 | 470 |
| complete_session_coverage_at_10 | 0.9043 | 0.8766 | 0.9298 | 470 |
| document_recall_at_10 | 0.9528 | 0.9362 | 0.9685 | 470 |
| turn_recall_at_10 | 0.9533 | 0.9366 | 0.9684 | 470 |
| returned_evidence_recall_at_10 | 0.9533 | 0.9366 | 0.9684 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.9213 | 0.8957 | 0.9447 | 470 |
| recall_at_20 | 0.9809 | 0.9701 | 0.9894 | 470 |
| hit_at_20 | 0.9936 | - | - |  |
| precision_at_20 | 0.0874 | - | - |  |
| ndcg_at_20 | 0.9011 | - | - |  |
| map_at_20 | 0.8599 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9617 | 0.9426 | 0.9787 | 470 |
| session_recall_at_20 | 0.9793 | 0.9684 | 0.9881 | 470 |
| complete_session_coverage_at_20 | 0.9553 | 0.9362 | 0.9723 | 470 |
| document_recall_at_20 | 0.9804 | 0.9697 | 0.9891 | 470 |
| turn_recall_at_20 | 0.9809 | 0.9701 | 0.9894 | 470 |
| returned_evidence_recall_at_20 | 0.9809 | 0.9701 | 0.9894 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.9617 | 0.9426 | 0.9787 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.560 | 0.853 | 0.853 | 0.561 | 0.311 | 0.558 | 0.302 |
| 5 | 0.918 | 0.962 | 0.878 | 0.845 | 0.851 | 0.915 | 0.834 |
| 10 | 0.953 | 0.977 | 0.893 | 0.856 | 0.921 | 0.949 | 0.904 |
| 20 | 0.981 | 0.994 | 0.901 | 0.860 | 0.962 | 0.979 | 0.955 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.561 | 0.560 | 0.560 | 0.311 |
| 5 | 0.917 | 0.918 | 0.918 | 0.851 |
| 10 | 0.953 | 0.953 | 0.953 | 0.921 |
| 20 | 0.980 | 0.981 | 0.981 | 0.962 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 57.1 | 0.2 | 0.006 | 0.006 | 0.006 | 0.006 |
| 1024 | 443.6 | 0.6 | 0.044 | 0.044 | 0.044 | 0.043 |
| 2048 | 1555.2 | 1.2 | 0.114 | 0.115 | 0.115 | 0.102 |
| 4096 | 3661.1 | 1.6 | 0.465 | 0.465 | 0.465 | 0.255 |
| 8192 | 7703.6 | 2.8 | 0.765 | 0.765 | 0.765 | 0.634 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.475 | 0.981 | 0.993 | 0.993 | 0.962 | 0.965 | 0.986 | 0.986 | - | - | 32530.7 | 8.5/9.3/13.8 | 78 |
| multi-session | 0.364 | 0.841 | 0.921 | 0.954 | 0.899 | 0.857 | 0.843 | 0.826 | - | - | 32882.2 | 8.4/9.1/10.1 | 133 |
| single-session-assistant | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - | - | 30451.8 | 8.6/9.1/9.4 | 56 |
| single-session-preference | 0.400 | 0.867 | 0.867 | 1.000 | 0.566 | 0.641 | 0.867 | 0.867 | - | - | 34985.8 | 8.5/9.1/9.2 | 30 |
| single-session-user | 0.938 | 1.000 | 1.000 | 1.000 | 0.960 | 0.970 | 1.000 | 1.000 | - | - | 31045.8 | 8.5/9.1/9.2 | 70 |
| temporal-reasoning | 0.450 | 0.890 | 0.938 | 0.977 | 0.861 | 0.860 | 0.898 | 0.850 | - | - | 33032.5 | 8.5/9.1/20.7 | 133 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 2957.73 |
| CPU user/system (s) | 11.16 / 1.30 |
| CPU total (s) | 12.46 |
| Wall duration (s) | 12.63 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | chars_div_4_estimate |
| Ingestion content tokens | 63276569 |
| Retrieval context tokens | 16232143 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
