# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** full_certification
- **Fairness track:** B_native_memory_engine
- **Commit:** f2def73a72b8 (dirty=False)
- **Config SHA-256:** 5f64d4ef22db4ab0ce90cf472388f276b908654b17f020ea756946436247d910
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
- **Duration:** 141.5s

- **Ingestion:** 5882 records in 22.90s (256.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6586 | - | - |  |
| precision_at_k | 0.0817 | - | - |  |
| mrr | 0.5525 | 0.5335 | 0.5712 | 1973 |
| ndcg_at_k | 0.5585 | 0.5403 | 0.5773 | 1973 |
| complete_evidence_coverage_at_k | 0.6107 | - | - |  |
| session_recall_at_k | 0.8940 | - | - |  |
| complete_session_coverage_at_k | 0.8520 | - | - |  |
| document_recall_at_k | 0.6586 | - | - |  |
| turn_recall_at_k | 0.6586 | - | - |  |
| returned_evidence_recall_at_k | 0.6586 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6107 | - | - |  |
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
| mean_context_tokens | 495.3701 | - | - |  |
| latency_p50_ms | 50.4606 | 48.8438 | 51.9953 | 1986 |
| latency_p95_ms | 67.4867 | 63.7087 | 73.9063 | 1986 |
| latency_p99_ms | 118.1453 | 112.7111 | 133.9500 | 1986 |
| latency_mean_ms | 53.3993 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 26.3726 | - | - |  |
| mean_rerank_calls | 1.4622 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4158 | 0.3949 | 0.4365 | 1973 |
| hit_at_1 | 0.4653 | - | - |  |
| precision_at_1 | 0.4653 | - | - |  |
| ndcg_at_1 | 0.4653 | - | - |  |
| map_at_1 | 0.4158 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3822 | 0.3614 | 0.4034 | 1973 |
| session_recall_at_1 | 0.6994 | 0.6804 | 0.7187 | 1973 |
| complete_session_coverage_at_1 | 0.6574 | 0.6361 | 0.6782 | 1973 |
| document_recall_at_1 | 0.4158 | 0.3949 | 0.4365 | 1973 |
| turn_recall_at_1 | 0.4158 | 0.3949 | 0.4365 | 1973 |
| returned_evidence_recall_at_1 | 0.4158 | 0.3949 | 0.4365 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3822 | 0.3614 | 0.4034 | 1973 |
| recall_at_5 | 0.6124 | 0.5924 | 0.6311 | 1973 |
| hit_at_5 | 0.6690 | - | - |  |
| precision_at_5 | 0.1483 | - | - |  |
| ndcg_at_5 | 0.5425 | - | - |  |
| map_at_5 | 0.5031 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5890 | 1973 |
| session_recall_at_5 | 0.8434 | 0.8286 | 0.8576 | 1973 |
| complete_session_coverage_at_5 | 0.7998 | 0.7821 | 0.8175 | 1973 |
| document_recall_at_5 | 0.6124 | 0.5924 | 0.6311 | 1973 |
| turn_recall_at_5 | 0.6124 | 0.5924 | 0.6311 | 1973 |
| returned_evidence_recall_at_5 | 0.6124 | 0.5924 | 0.6311 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5890 | 1973 |
| recall_at_10 | 0.6586 | 0.6382 | 0.6777 | 1973 |
| hit_at_10 | 0.7141 | - | - |  |
| precision_at_10 | 0.0817 | - | - |  |
| ndcg_at_10 | 0.5585 | - | - |  |
| map_at_10 | 0.5112 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6107 | 0.5879 | 0.6330 | 1973 |
| session_recall_at_10 | 0.8940 | 0.8817 | 0.9055 | 1973 |
| complete_session_coverage_at_10 | 0.8520 | 0.8363 | 0.8677 | 1973 |
| document_recall_at_10 | 0.6586 | 0.6382 | 0.6777 | 1973 |
| turn_recall_at_10 | 0.6586 | 0.6382 | 0.6777 | 1973 |
| returned_evidence_recall_at_10 | 0.6586 | 0.6382 | 0.6777 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6107 | 0.5879 | 0.6330 | 1973 |
| recall_at_20 | 0.6876 | 0.6679 | 0.7064 | 1973 |
| hit_at_20 | 0.7425 | - | - |  |
| precision_at_20 | 0.0434 | - | - |  |
| ndcg_at_20 | 0.5668 | - | - |  |
| map_at_20 | 0.5139 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6356 | 0.6133 | 0.6564 | 1973 |
| session_recall_at_20 | 0.9399 | 0.9302 | 0.9485 | 1973 |
| complete_session_coverage_at_20 | 0.9067 | 0.8936 | 0.9194 | 1973 |
| document_recall_at_20 | 0.6876 | 0.6679 | 0.7064 | 1973 |
| turn_recall_at_20 | 0.6876 | 0.6679 | 0.7064 | 1973 |
| returned_evidence_recall_at_20 | 0.6876 | 0.6679 | 0.7064 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6356 | 0.6133 | 0.6564 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.416 | 0.465 | 0.465 | 0.416 | 0.382 | 0.699 | 0.657 |
| 5 | 0.612 | 0.669 | 0.543 | 0.503 | 0.568 | 0.843 | 0.800 |
| 10 | 0.659 | 0.714 | 0.559 | 0.511 | 0.611 | 0.894 | 0.852 |
| 20 | 0.688 | 0.743 | 0.567 | 0.514 | 0.636 | 0.940 | 0.907 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.416 | 0.416 | 0.416 | 0.382 |
| 5 | 0.612 | 0.612 | 0.612 | 0.568 |
| 10 | 0.659 | 0.659 | 0.659 | 0.611 |
| 20 | 0.688 | 0.688 | 0.688 | 0.636 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.1 | 10.7 | 0.658 | 0.658 | 0.658 | 0.611 |
| 1024 | 891.0 | 19.3 | 0.684 | 0.684 | 0.684 | 0.633 |
| 2048 | 931.0 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |
| 4096 | 931.0 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |
| 8192 | 931.0 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.359 | 0.578 | 0.638 | 0.680 | 0.456 | 0.498 | 0.630 | 0.946 | - | - | 479.5 | 53.3/61.4/109.1 | 446 |
| multi_hop | 0.152 | 0.372 | 0.432 | 0.487 | 0.506 | 0.389 | 0.198 | 0.432 | - | - | 509.9 | 55.6/80.2/132.0 | 282 |
| open_domain | 0.158 | 0.308 | 0.350 | 0.363 | 0.296 | 0.282 | 0.270 | 0.506 | - | - | 457.8 | 57.2/99.9/163.6 | 96 |
| single_hop | 0.517 | 0.711 | 0.746 | 0.762 | 0.614 | 0.641 | 0.735 | 0.957 | - | - | 507.9 | 47.3/63.1/112.5 | 841 |
| temporal | 0.530 | 0.695 | 0.741 | 0.768 | 0.637 | 0.650 | 0.713 | 0.906 | - | - | 483.2 | 47.0/78.1/164.9 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 733.72 |
| CPU user/system (s) | 68.08 / 13.04 |
| CPU total (s) | 81.12 |
| Wall duration (s) | 141.53 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 276726 |
| Retrieval context tokens | 983805 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
