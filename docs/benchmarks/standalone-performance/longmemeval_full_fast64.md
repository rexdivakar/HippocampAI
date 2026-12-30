# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 533b8ac2f70e (dirty=False)
- **Config SHA-256:** f7bf40e00f23bf171325dc102b62239de63f6c76afee20e678affaf3448f6aa8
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
- **Duration:** 295.1s

- **Ingestion:** 23867 records in 238.08s (100.2 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9753 | - | - |  |
| precision_at_k | 0.1745 | - | - |  |
| mrr | 0.8996 | 0.8789 | 0.9208 | 470 |
| ndcg_at_k | 0.9018 | 0.8844 | 0.9190 | 470 |
| complete_evidence_coverage_at_k | 0.9574 | - | - |  |
| session_recall_at_k | 0.9715 | - | - |  |
| complete_session_coverage_at_k | 0.9447 | - | - |  |
| document_recall_at_k | 0.9749 | - | - |  |
| turn_recall_at_k | 0.9753 | - | - |  |
| returned_evidence_recall_at_k | 0.9579 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.9255 | - | - |  |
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
| mean_context_tokens | 3210.9780 | - | - |  |
| latency_p50_ms | 75.7488 | 73.2609 | 77.9839 | 500 |
| latency_p95_ms | 131.4916 | 119.6402 | 148.0096 | 500 |
| latency_p99_ms | 186.3217 | 165.1671 | 205.0934 | 500 |
| latency_mean_ms | 81.1423 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 25.8100 | - | - |  |
| mean_rerank_calls | 1.4640 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5564 | 0.5260 | 0.5881 | 470 |
| hit_at_1 | 0.8383 | - | - |  |
| precision_at_1 | 0.8383 | - | - |  |
| ndcg_at_1 | 0.8383 | - | - |  |
| map_at_1 | 0.5544 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3106 | 0.2681 | 0.3553 | 470 |
| session_recall_at_1 | 0.5498 | 0.5191 | 0.5814 | 470 |
| complete_session_coverage_at_1 | 0.3000 | 0.2596 | 0.3468 | 470 |
| document_recall_at_1 | 0.5544 | 0.5239 | 0.5861 | 470 |
| turn_recall_at_1 | 0.5564 | 0.5260 | 0.5881 | 470 |
| returned_evidence_recall_at_1 | 0.5564 | 0.5260 | 0.5881 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.3106 | 0.2681 | 0.3553 | 470 |
| recall_at_5 | 0.9441 | 0.9262 | 0.9598 | 470 |
| hit_at_5 | 0.9787 | - | - |  |
| precision_at_5 | 0.3328 | - | - |  |
| ndcg_at_5 | 0.8885 | - | - |  |
| map_at_5 | 0.8491 | - | - |  |
| complete_evidence_coverage_at_5 | 0.8957 | 0.8660 | 0.9234 | 470 |
| session_recall_at_5 | 0.9403 | 0.9224 | 0.9560 | 470 |
| complete_session_coverage_at_5 | 0.8830 | 0.8532 | 0.9128 | 470 |
| document_recall_at_5 | 0.9437 | 0.9254 | 0.9596 | 470 |
| turn_recall_at_5 | 0.9441 | 0.9262 | 0.9598 | 470 |
| returned_evidence_recall_at_5 | 0.9421 | 0.9239 | 0.9582 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.8936 | 0.8638 | 0.9213 | 470 |
| recall_at_10 | 0.9753 | 0.9621 | 0.9863 | 470 |
| hit_at_10 | 0.9872 | - | - |  |
| precision_at_10 | 0.1745 | - | - |  |
| ndcg_at_10 | 0.9018 | - | - |  |
| map_at_10 | 0.8603 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9574 | 0.9383 | 0.9745 | 470 |
| session_recall_at_10 | 0.9715 | 0.9581 | 0.9835 | 470 |
| complete_session_coverage_at_10 | 0.9447 | 0.9234 | 0.9660 | 470 |
| document_recall_at_10 | 0.9749 | 0.9614 | 0.9859 | 470 |
| turn_recall_at_10 | 0.9753 | 0.9621 | 0.9863 | 470 |
| returned_evidence_recall_at_10 | 0.9579 | 0.9413 | 0.9717 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.9255 | 0.9000 | 0.9468 | 470 |
| recall_at_20 | 0.9935 | 0.9862 | 0.9993 | 470 |
| hit_at_20 | 0.9957 | - | - |  |
| precision_at_20 | 0.0894 | - | - |  |
| ndcg_at_20 | 0.9078 | - | - |  |
| map_at_20 | 0.8632 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9894 | 0.9787 | 0.9979 | 470 |
| session_recall_at_20 | 0.9922 | 0.9855 | 0.9975 | 470 |
| complete_session_coverage_at_20 | 0.9830 | 0.9702 | 0.9936 | 470 |
| document_recall_at_20 | 0.9934 | 0.9862 | 0.9993 | 470 |
| turn_recall_at_20 | 0.9935 | 0.9862 | 0.9993 | 470 |
| returned_evidence_recall_at_20 | 0.9734 | 0.9606 | 0.9840 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.9447 | 0.9213 | 0.9638 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.556 | 0.838 | 0.838 | 0.554 | 0.311 | 0.550 | 0.300 |
| 5 | 0.944 | 0.979 | 0.889 | 0.849 | 0.896 | 0.940 | 0.883 |
| 10 | 0.975 | 0.987 | 0.902 | 0.860 | 0.957 | 0.971 | 0.945 |
| 20 | 0.994 | 0.996 | 0.908 | 0.863 | 0.989 | 0.992 | 0.983 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.554 | 0.556 | 0.556 | 0.311 |
| 5 | 0.944 | 0.944 | 0.942 | 0.894 |
| 10 | 0.975 | 0.975 | 0.958 | 0.926 |
| 20 | 0.993 | 0.994 | 0.973 | 0.945 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 478.5 | 2.0 | 0.237 | 0.235 | 0.231 | 0.043 |
| 1024 | 991.8 | 2.5 | 0.507 | 0.508 | 0.502 | 0.262 |
| 2048 | 2015.7 | 4.9 | 0.902 | 0.901 | 0.891 | 0.811 |
| 4096 | 4035.5 | 16.3 | 0.987 | 0.987 | 0.967 | 0.938 |
| 8192 | 4576.0 | 20.0 | 0.993 | 0.994 | 0.973 | 0.945 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.465 | 0.986 | 0.993 | 1.000 | 0.956 | 0.949 | 0.986 | 0.986 | - | - | 3165.6 | 72.8/95.0/133.4 | 78 |
| multi-session | 0.367 | 0.895 | 0.962 | 0.994 | 0.906 | 0.882 | 0.917 | 0.901 | - | - | 3153.9 | 70.5/99.8/143.5 | 133 |
| single-session-assistant | 0.964 | 1.000 | 1.000 | 1.000 | 0.982 | 0.987 | 1.000 | 1.000 | - | - | 3646.7 | 108.7/179.0/200.2 | 56 |
| single-session-preference | 0.567 | 0.967 | 0.967 | 1.000 | 0.727 | 0.787 | 0.967 | 0.967 | - | - | 3309.0 | 89.0/142.7/174.4 | 30 |
| single-session-user | 0.828 | 0.984 | 1.000 | 1.000 | 0.899 | 0.924 | 1.000 | 1.000 | - | - | 3105.7 | 59.0/84.8/127.8 | 70 |
| temporal-reasoning | 0.470 | 0.917 | 0.957 | 0.982 | 0.867 | 0.872 | 0.937 | 0.906 | - | - | 3144.6 | 83.0/112.2/168.8 | 133 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 2714.91 |
| CPU user/system (s) | 252.65 / 44.80 |
| CPU total (s) | 297.45 |
| Wall duration (s) | 295.08 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 58691925 |
| Retrieval context tokens | 1605489 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
