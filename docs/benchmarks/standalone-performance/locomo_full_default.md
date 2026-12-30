# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 76e4c1cb97f4 (dirty=False)
- **Config SHA-256:** 109aa952b745cd377e0a361c0cf6f0ae491e397e076021abf7fff3307886d8b8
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
- **Duration:** 110.8s

- **Ingestion:** 5882 records in 22.86s (257.2 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6615 | - | - |  |
| precision_at_k | 0.0821 | - | - |  |
| mrr | 0.5493 | 0.5297 | 0.5681 | 1973 |
| ndcg_at_k | 0.5570 | 0.5392 | 0.5753 | 1973 |
| complete_evidence_coverage_at_k | 0.6133 | - | - |  |
| session_recall_at_k | 0.8885 | - | - |  |
| complete_session_coverage_at_k | 0.8459 | - | - |  |
| document_recall_at_k | 0.6615 | - | - |  |
| turn_recall_at_k | 0.6615 | - | - |  |
| returned_evidence_recall_at_k | 0.6615 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6133 | - | - |  |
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
| mean_context_tokens | 495.1692 | - | - |  |
| latency_p50_ms | 35.0504 | 33.8804 | 35.8764 | 1986 |
| latency_p95_ms | 48.3390 | 46.4985 | 52.4807 | 1986 |
| latency_p99_ms | 87.0091 | 79.8896 | 96.9935 | 1986 |
| latency_mean_ms | 37.7272 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 26.3303 | - | - |  |
| mean_rerank_calls | 1.4587 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4107 | 0.3898 | 0.4311 | 1973 |
| hit_at_1 | 0.4602 | - | - |  |
| precision_at_1 | 0.4602 | - | - |  |
| ndcg_at_1 | 0.4602 | - | - |  |
| map_at_1 | 0.4107 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3771 | 0.3558 | 0.3974 | 1973 |
| session_recall_at_1 | 0.6956 | 0.6767 | 0.7151 | 1973 |
| complete_session_coverage_at_1 | 0.6528 | 0.6305 | 0.6741 | 1973 |
| document_recall_at_1 | 0.4107 | 0.3898 | 0.4311 | 1973 |
| turn_recall_at_1 | 0.4107 | 0.3898 | 0.4311 | 1973 |
| returned_evidence_recall_at_1 | 0.4107 | 0.3898 | 0.4311 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3771 | 0.3558 | 0.3974 | 1973 |
| recall_at_5 | 0.6120 | 0.5902 | 0.6318 | 1973 |
| hit_at_5 | 0.6675 | - | - |  |
| precision_at_5 | 0.1478 | - | - |  |
| ndcg_at_5 | 0.5398 | - | - |  |
| map_at_5 | 0.4998 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5900 | 1973 |
| session_recall_at_5 | 0.8403 | 0.8252 | 0.8542 | 1973 |
| complete_session_coverage_at_5 | 0.7962 | 0.7785 | 0.8145 | 1973 |
| document_recall_at_5 | 0.6120 | 0.5902 | 0.6318 | 1973 |
| turn_recall_at_5 | 0.6120 | 0.5902 | 0.6318 | 1973 |
| returned_evidence_recall_at_5 | 0.6120 | 0.5902 | 0.6318 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5900 | 1973 |
| recall_at_10 | 0.6615 | 0.6414 | 0.6816 | 1973 |
| hit_at_10 | 0.7172 | - | - |  |
| precision_at_10 | 0.0821 | - | - |  |
| ndcg_at_10 | 0.5570 | - | - |  |
| map_at_10 | 0.5084 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6133 | 0.5905 | 0.6356 | 1973 |
| session_recall_at_10 | 0.8885 | 0.8761 | 0.9012 | 1973 |
| complete_session_coverage_at_10 | 0.8459 | 0.8297 | 0.8611 | 1973 |
| document_recall_at_10 | 0.6615 | 0.6414 | 0.6816 | 1973 |
| turn_recall_at_10 | 0.6615 | 0.6414 | 0.6816 | 1973 |
| returned_evidence_recall_at_10 | 0.6615 | 0.6414 | 0.6816 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6133 | 0.5905 | 0.6356 | 1973 |
| recall_at_20 | 0.6882 | 0.6687 | 0.7070 | 1973 |
| hit_at_20 | 0.7430 | - | - |  |
| precision_at_20 | 0.0435 | - | - |  |
| ndcg_at_20 | 0.5647 | - | - |  |
| map_at_20 | 0.5110 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6361 | 0.6138 | 0.6579 | 1973 |
| session_recall_at_20 | 0.9406 | 0.9312 | 0.9493 | 1973 |
| complete_session_coverage_at_20 | 0.9072 | 0.8941 | 0.9199 | 1973 |
| document_recall_at_20 | 0.6882 | 0.6687 | 0.7070 | 1973 |
| turn_recall_at_20 | 0.6882 | 0.6687 | 0.7070 | 1973 |
| returned_evidence_recall_at_20 | 0.6882 | 0.6687 | 0.7070 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6361 | 0.6138 | 0.6579 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.411 | 0.460 | 0.460 | 0.411 | 0.377 | 0.696 | 0.653 |
| 5 | 0.612 | 0.668 | 0.540 | 0.500 | 0.568 | 0.840 | 0.796 |
| 10 | 0.662 | 0.717 | 0.557 | 0.508 | 0.613 | 0.889 | 0.846 |
| 20 | 0.688 | 0.743 | 0.565 | 0.511 | 0.636 | 0.941 | 0.907 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.411 | 0.411 | 0.411 | 0.377 |
| 5 | 0.612 | 0.612 | 0.612 | 0.568 |
| 10 | 0.662 | 0.662 | 0.662 | 0.613 |
| 20 | 0.688 | 0.688 | 0.688 | 0.636 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.4 | 10.8 | 0.659 | 0.659 | 0.659 | 0.612 |
| 1024 | 890.6 | 19.3 | 0.686 | 0.686 | 0.686 | 0.635 |
| 2048 | 930.5 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |
| 4096 | 930.5 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |
| 8192 | 930.5 | 20.0 | 0.688 | 0.688 | 0.688 | 0.636 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.357 | 0.580 | 0.642 | 0.683 | 0.454 | 0.498 | 0.635 | 0.944 | - | - | 478.9 | 38.1/45.8/64.1 | 446 |
| multi_hop | 0.149 | 0.365 | 0.431 | 0.484 | 0.501 | 0.387 | 0.198 | 0.417 | - | - | 509.4 | 39.6/63.0/97.0 | 282 |
| open_domain | 0.158 | 0.319 | 0.350 | 0.363 | 0.295 | 0.282 | 0.270 | 0.494 | - | - | 458.0 | 40.9/65.3/125.6 | 96 |
| single_hop | 0.510 | 0.715 | 0.751 | 0.762 | 0.612 | 0.640 | 0.739 | 0.954 | - | - | 508.4 | 32.8/48.3/81.7 | 841 |
| temporal | 0.524 | 0.683 | 0.739 | 0.770 | 0.631 | 0.645 | 0.709 | 0.897 | - | - | 481.7 | 31.8/53.4/137.8 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 933.33 |
| CPU user/system (s) | 62.17 / 8.45 |
| CPU total (s) | 70.62 |
| Wall duration (s) | 110.82 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 276726 |
| Retrieval context tokens | 983406 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
