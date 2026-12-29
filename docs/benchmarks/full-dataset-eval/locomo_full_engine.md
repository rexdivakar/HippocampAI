# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** 61b7f2df0c7cfc94657d4d49faba0ccf969e8e5a43c5f94dc4171a7a2f852e54
- **Dataset SHA-256:** 79fa87e90f040813
- **Dataset version / revision:** - / 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)
- **Samples:** 10
- **Questions:** 1986 (planned 1986)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 107.3s

- **Ingestion:** 5882 records in 22.66s (259.6 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6659 | - | - |  |
| precision_at_k | 0.0825 | - | - |  |
| mrr | 0.5558 | 0.5367 | 0.5751 | 1973 |
| ndcg_at_k | 0.5632 | 0.5451 | 0.5811 | 1973 |
| complete_evidence_coverage_at_k | 0.6183 | - | - |  |
| session_recall_at_k | 0.8900 | - | - |  |
| complete_session_coverage_at_k | 0.8474 | - | - |  |
| document_recall_at_k | 0.6659 | - | - |  |
| turn_recall_at_k | 0.6659 | - | - |  |
| returned_evidence_recall_at_k | 0.6659 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6183 | - | - |  |
| returned_evidence_scored_questions | 1973.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 1973.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 1973.0000 | - | - |  |
| total_questions | 1986.0000 | - | - |  |
| mean_context_tokens | 496.1682 | - | - |  |
| latency_p50_ms | 33.8695 | 32.8198 | 34.9962 | 1986 |
| latency_p95_ms | 48.1073 | 45.3881 | 51.7747 | 1986 |
| latency_p99_ms | 80.0062 | 75.9995 | 98.1848 | 1986 |
| latency_mean_ms | 36.3222 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 26.3424 | - | - |  |
| mean_rerank_calls | 1.4597 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4178 | 0.3969 | 0.4385 | 1973 |
| hit_at_1 | 0.4673 | - | - |  |
| precision_at_1 | 0.4673 | - | - |  |
| ndcg_at_1 | 0.4673 | - | - |  |
| map_at_1 | 0.4178 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3842 | 0.3629 | 0.4050 | 1973 |
| session_recall_at_1 | 0.7038 | 0.6842 | 0.7229 | 1973 |
| complete_session_coverage_at_1 | 0.6609 | 0.6396 | 0.6822 | 1973 |
| document_recall_at_1 | 0.4178 | 0.3969 | 0.4385 | 1973 |
| turn_recall_at_1 | 0.4178 | 0.3969 | 0.4385 | 1973 |
| returned_evidence_recall_at_1 | 0.4178 | 0.3969 | 0.4385 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3842 | 0.3629 | 0.4050 | 1973 |
| recall_at_5 | 0.6178 | 0.5976 | 0.6371 | 1973 |
| hit_at_5 | 0.6731 | - | - |  |
| precision_at_5 | 0.1491 | - | - |  |
| ndcg_at_5 | 0.5464 | - | - |  |
| map_at_5 | 0.5068 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5743 | 0.5514 | 0.5966 | 1973 |
| session_recall_at_5 | 0.8423 | 0.8272 | 0.8566 | 1973 |
| complete_session_coverage_at_5 | 0.7988 | 0.7810 | 0.8165 | 1973 |
| document_recall_at_5 | 0.6178 | 0.5976 | 0.6371 | 1973 |
| turn_recall_at_5 | 0.6178 | 0.5976 | 0.6371 | 1973 |
| returned_evidence_recall_at_5 | 0.6178 | 0.5976 | 0.6371 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5743 | 0.5514 | 0.5966 | 1973 |
| recall_at_10 | 0.6659 | 0.6458 | 0.6857 | 1973 |
| hit_at_10 | 0.7207 | - | - |  |
| precision_at_10 | 0.0825 | - | - |  |
| ndcg_at_10 | 0.5632 | - | - |  |
| map_at_10 | 0.5153 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6183 | 0.5971 | 0.6401 | 1973 |
| session_recall_at_10 | 0.8900 | 0.8778 | 0.9025 | 1973 |
| complete_session_coverage_at_10 | 0.8474 | 0.8317 | 0.8626 | 1973 |
| document_recall_at_10 | 0.6659 | 0.6458 | 0.6857 | 1973 |
| turn_recall_at_10 | 0.6659 | 0.6458 | 0.6857 | 1973 |
| returned_evidence_recall_at_10 | 0.6659 | 0.6458 | 0.6857 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6183 | 0.5971 | 0.6401 | 1973 |
| recall_at_20 | 0.6920 | 0.6723 | 0.7102 | 1973 |
| hit_at_20 | 0.7461 | - | - |  |
| precision_at_20 | 0.0437 | - | - |  |
| ndcg_at_20 | 0.5708 | - | - |  |
| map_at_20 | 0.5178 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6406 | 0.6189 | 0.6619 | 1973 |
| session_recall_at_20 | 0.9394 | 0.9297 | 0.9481 | 1973 |
| complete_session_coverage_at_20 | 0.9067 | 0.8931 | 0.9194 | 1973 |
| document_recall_at_20 | 0.6920 | 0.6723 | 0.7102 | 1973 |
| turn_recall_at_20 | 0.6920 | 0.6723 | 0.7102 | 1973 |
| returned_evidence_recall_at_20 | 0.6920 | 0.6723 | 0.7102 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6406 | 0.6189 | 0.6619 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.418 | 0.467 | 0.467 | 0.418 | 0.384 | 0.704 | 0.661 |
| 5 | 0.618 | 0.673 | 0.546 | 0.507 | 0.574 | 0.842 | 0.799 |
| 10 | 0.666 | 0.721 | 0.563 | 0.515 | 0.618 | 0.890 | 0.847 |
| 20 | 0.692 | 0.746 | 0.571 | 0.518 | 0.641 | 0.939 | 0.907 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.418 | 0.418 | 0.418 | 0.384 |
| 5 | 0.618 | 0.618 | 0.618 | 0.574 |
| 10 | 0.666 | 0.666 | 0.666 | 0.618 |
| 20 | 0.692 | 0.692 | 0.692 | 0.641 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.4 | 10.7 | 0.664 | 0.664 | 0.664 | 0.617 |
| 1024 | 891.6 | 19.3 | 0.690 | 0.690 | 0.690 | 0.640 |
| 2048 | 931.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |
| 4096 | 931.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |
| 8192 | 931.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.368 | 0.589 | 0.651 | 0.692 | 0.465 | 0.509 | 0.646 | 0.944 | - | - | 480.4 | 36.2/43.1/62.1 | 446 |
| multi_hop | 0.149 | 0.370 | 0.437 | 0.488 | 0.504 | 0.390 | 0.201 | 0.421 | - | - | 509.8 | 37.7/59.1/99.0 | 282 |
| open_domain | 0.158 | 0.319 | 0.350 | 0.363 | 0.295 | 0.282 | 0.270 | 0.506 | - | - | 459.0 | 39.1/56.5/130.4 | 96 |
| single_hop | 0.517 | 0.719 | 0.754 | 0.765 | 0.618 | 0.646 | 0.743 | 0.955 | - | - | 509.5 | 31.4/46.2/76.1 | 841 |
| temporal | 0.534 | 0.690 | 0.741 | 0.769 | 0.638 | 0.651 | 0.713 | 0.897 | - | - | 482.4 | 30.7/52.7/142.0 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 982.33 |
| CPU user/system (s) | 58.62 / 10.82 |
| CPU total (s) | 69.43 |
| Wall duration (s) | 107.33 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 276726 |
| Retrieval context tokens | 985390 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
