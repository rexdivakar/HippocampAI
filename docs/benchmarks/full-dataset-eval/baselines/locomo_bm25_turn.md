# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** A_controlled_retrieval
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** 4e9425c28e44050e4ef6ca753e71e8f63fc53a97cddbffe18713b4a92d957d51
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
- **Duration:** 8.9s

- **Ingestion:** 5882 records in 0.03s (211387.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.5640 | - | - |  |
| precision_at_k | 0.0652 | - | - |  |
| mrr | 0.3954 | 0.3760 | 0.4142 | 1973 |
| ndcg_at_k | 0.4232 | 0.4053 | 0.4413 | 1973 |
| complete_evidence_coverage_at_k | 0.5276 | - | - |  |
| session_recall_at_k | 0.8726 | - | - |  |
| complete_session_coverage_at_k | 0.8272 | - | - |  |
| document_recall_at_k | 0.5640 | - | - |  |
| turn_recall_at_k | 0.5640 | - | - |  |
| returned_evidence_recall_at_k | 0.5640 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.5276 | - | - |  |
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
| mean_context_tokens | 474.8348 | - | - |  |
| latency_p50_ms | 4.4374 | 4.4001 | 4.4691 | 1986 |
| latency_p95_ms | 5.2508 | 5.2120 | 5.2959 | 1986 |
| latency_p99_ms | 5.6128 | 5.5223 | 5.7438 | 1986 |
| latency_mean_ms | 4.2764 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.2731 | 0.2542 | 0.2920 | 1973 |
| hit_at_1 | 0.2970 | - | - |  |
| precision_at_1 | 0.2970 | - | - |  |
| ndcg_at_1 | 0.2970 | - | - |  |
| map_at_1 | 0.2731 | - | - |  |
| complete_evidence_coverage_at_1 | 0.2570 | 0.2377 | 0.2757 | 1973 |
| session_recall_at_1 | 0.5800 | 0.5592 | 0.6010 | 1973 |
| complete_session_coverage_at_1 | 0.5535 | 0.5327 | 0.5753 | 1973 |
| document_recall_at_1 | 0.2731 | 0.2542 | 0.2920 | 1973 |
| turn_recall_at_1 | 0.2731 | 0.2542 | 0.2920 | 1973 |
| returned_evidence_recall_at_1 | 0.2731 | 0.2542 | 0.2920 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.2570 | 0.2377 | 0.2757 | 1973 |
| recall_at_5 | 0.4853 | 0.4632 | 0.5072 | 1973 |
| hit_at_5 | 0.5261 | - | - |  |
| precision_at_5 | 0.1093 | - | - |  |
| ndcg_at_5 | 0.3964 | - | - |  |
| map_at_5 | 0.3572 | - | - |  |
| complete_evidence_coverage_at_5 | 0.4541 | 0.4323 | 0.4769 | 1973 |
| session_recall_at_5 | 0.8053 | 0.7884 | 0.8214 | 1973 |
| complete_session_coverage_at_5 | 0.7628 | 0.7440 | 0.7816 | 1973 |
| document_recall_at_5 | 0.4853 | 0.4632 | 0.5072 | 1973 |
| turn_recall_at_5 | 0.4853 | 0.4632 | 0.5072 | 1973 |
| returned_evidence_recall_at_5 | 0.4853 | 0.4632 | 0.5072 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.4541 | 0.4323 | 0.4769 | 1973 |
| recall_at_10 | 0.5640 | 0.5444 | 0.5859 | 1973 |
| hit_at_10 | 0.6113 | - | - |  |
| precision_at_10 | 0.0652 | - | - |  |
| ndcg_at_10 | 0.4232 | - | - |  |
| map_at_10 | 0.3688 | - | - |  |
| complete_evidence_coverage_at_10 | 0.5276 | 0.5063 | 0.5509 | 1973 |
| session_recall_at_10 | 0.8726 | 0.8583 | 0.8853 | 1973 |
| complete_session_coverage_at_10 | 0.8272 | 0.8099 | 0.8439 | 1973 |
| document_recall_at_10 | 0.5640 | 0.5444 | 0.5859 | 1973 |
| turn_recall_at_10 | 0.5640 | 0.5444 | 0.5859 | 1973 |
| returned_evidence_recall_at_10 | 0.5640 | 0.5444 | 0.5859 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.5276 | 0.5063 | 0.5509 | 1973 |
| recall_at_20 | 0.6358 | 0.6152 | 0.6574 | 1973 |
| hit_at_20 | 0.6898 | - | - |  |
| precision_at_20 | 0.0378 | - | - |  |
| ndcg_at_20 | 0.4430 | - | - |  |
| map_at_20 | 0.3747 | - | - |  |
| complete_evidence_coverage_at_20 | 0.5930 | 0.5712 | 0.6148 | 1973 |
| session_recall_at_20 | 0.9265 | 0.9162 | 0.9362 | 1973 |
| complete_session_coverage_at_20 | 0.8834 | 0.8692 | 0.8971 | 1973 |
| document_recall_at_20 | 0.6358 | 0.6152 | 0.6574 | 1973 |
| turn_recall_at_20 | 0.6358 | 0.6152 | 0.6574 | 1973 |
| returned_evidence_recall_at_20 | 0.6358 | 0.6152 | 0.6574 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.5930 | 0.5712 | 0.6148 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.273 | 0.297 | 0.297 | 0.273 | 0.257 | 0.580 | 0.553 |
| 5 | 0.485 | 0.526 | 0.396 | 0.357 | 0.454 | 0.805 | 0.763 |
| 10 | 0.564 | 0.611 | 0.423 | 0.369 | 0.528 | 0.873 | 0.827 |
| 20 | 0.636 | 0.690 | 0.443 | 0.375 | 0.593 | 0.927 | 0.883 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.273 | 0.273 | 0.273 | 0.257 |
| 5 | 0.485 | 0.485 | 0.485 | 0.454 |
| 10 | 0.564 | 0.564 | 0.564 | 0.528 |
| 20 | 0.636 | 0.636 | 0.636 | 0.593 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 494.9 | 10.9 | 0.572 | 0.572 | 0.572 | 0.536 |
| 1024 | 914.2 | 19.3 | 0.634 | 0.634 | 0.634 | 0.591 |
| 2048 | 957.3 | 20.0 | 0.636 | 0.636 | 0.636 | 0.593 |
| 4096 | 957.3 | 20.0 | 0.636 | 0.636 | 0.636 | 0.593 |
| 8192 | 957.3 | 20.0 | 0.636 | 0.636 | 0.636 | 0.593 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.312 | 0.555 | 0.642 | 0.719 | 0.424 | 0.473 | 0.635 | 0.946 | - | - | 475.2 | 4.5/5.3/5.5 | 446 |
| multi_hop | 0.046 | 0.147 | 0.219 | 0.286 | 0.208 | 0.162 | 0.072 | 0.306 | - | - | 476.8 | 4.3/5.1/5.4 | 282 |
| open_domain | 0.076 | 0.183 | 0.286 | 0.344 | 0.209 | 0.192 | 0.202 | 0.596 | - | - | 477.1 | 4.3/5.1/5.4 | 96 |
| single_hop | 0.338 | 0.565 | 0.642 | 0.713 | 0.447 | 0.489 | 0.630 | 0.951 | - | - | 470.8 | 4.5/5.3/5.9 | 841 |
| temporal | 0.302 | 0.558 | 0.627 | 0.701 | 0.436 | 0.472 | 0.597 | 0.853 | - | - | 482.4 | 4.3/5.0/5.5 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 527.69 |
| CPU user/system (s) | 8.82 / 0.07 |
| CPU total (s) | 8.89 |
| Wall duration (s) | 8.86 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | chars_div_4_estimate |
| Ingestion content tokens | 253930 |
| Retrieval context tokens | 943022 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
