# HippocampAI Quality Eval - memoryagentbench

- **Result label:** adapted
- **Evaluation class:** diagnostic_ablation
- **Fairness track:** B_native_memory_engine
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** 61a8493ad1d8b485b3b6549d89eb8354222a437ba685dd9b81bc437d28132826
- **Dataset SHA-256:** 24d5c3f09ce0ce15
- **Dataset version / revision:** - / -
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 8
- **Questions:** 800 (planned 800)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 88.8s

- **Ingestion:** 2602 records in 22.52s (115.6 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | - | - | - |  |
| precision_at_k | - | - | - |  |
| mrr | - | - | - |  |
| ndcg_at_k | - | - | - |  |
| complete_evidence_coverage_at_k | - | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| document_recall_at_k | - | - | - |  |
| turn_recall_at_k | - | - | - |  |
| returned_evidence_recall_at_k | - | - | - |  |
| complete_returned_evidence_coverage_at_k | - | - | - |  |
| returned_evidence_scored_questions | 0.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 0.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 0.0000 | - | - |  |
| total_questions | 800.0000 | - | - |  |
| mean_context_tokens | 2883.4812 | - | - |  |
| latency_p50_ms | 37.9023 | 37.1840 | 38.4065 | 800 |
| latency_p95_ms | 51.7660 | 50.8801 | 52.9043 | 800 |
| latency_p99_ms | 75.4500 | 56.2691 | 247.4463 | 800 |
| latency_mean_ms | 56.6274 | - | - |  |
| latency_count | 800.0000 | - | - |  |
| mean_rerank_pairs | 24.6250 | - | - |  |
| mean_rerank_calls | 1.4750 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | - | - | - |  |
| hit_at_1 | - | - | - |  |
| precision_at_1 | - | - | - |  |
| ndcg_at_1 | - | - | - |  |
| map_at_1 | - | - | - |  |
| complete_evidence_coverage_at_1 | - | - | - |  |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| document_recall_at_1 | - | - | - |  |
| turn_recall_at_1 | - | - | - |  |
| returned_evidence_recall_at_1 | - | - | - |  |
| complete_returned_evidence_coverage_at_1 | - | - | - |  |
| recall_at_5 | - | - | - |  |
| hit_at_5 | - | - | - |  |
| precision_at_5 | - | - | - |  |
| ndcg_at_5 | - | - | - |  |
| map_at_5 | - | - | - |  |
| complete_evidence_coverage_at_5 | - | - | - |  |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| document_recall_at_5 | - | - | - |  |
| turn_recall_at_5 | - | - | - |  |
| returned_evidence_recall_at_5 | - | - | - |  |
| complete_returned_evidence_coverage_at_5 | - | - | - |  |
| recall_at_10 | - | - | - |  |
| hit_at_10 | - | - | - |  |
| precision_at_10 | - | - | - |  |
| ndcg_at_10 | - | - | - |  |
| map_at_10 | - | - | - |  |
| complete_evidence_coverage_at_10 | - | - | - |  |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| document_recall_at_10 | - | - | - |  |
| turn_recall_at_10 | - | - | - |  |
| returned_evidence_recall_at_10 | - | - | - |  |
| complete_returned_evidence_coverage_at_10 | - | - | - |  |
| recall_at_20 | - | - | - |  |
| hit_at_20 | - | - | - |  |
| precision_at_20 | - | - | - |  |
| ndcg_at_20 | - | - | - |  |
| map_at_20 | - | - | - |  |
| complete_evidence_coverage_at_20 | - | - | - |  |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| document_recall_at_20 | - | - | - |  |
| turn_recall_at_20 | - | - | - |  |
| returned_evidence_recall_at_20 | - | - | - |  |
| complete_returned_evidence_coverage_at_20 | - | - | - |  |
| metric_scored_questions | 0.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | - | - | - | - | - | - | - |
| 5 | - | - | - | - | - | - | - |
| 10 | - | - | - | - | - | - | - |
| 20 | - | - | - | - | - | - | - |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | - | - | - | - |
| 5 | - | - | - | - |
| 10 | - | - | - | - |
| 20 | - | - | - | - |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 294.3 | 1.0 | - | - | - | - |
| 1024 | 868.7 | 3.0 | - | - | - | - |
| 2048 | 1965.9 | 6.8 | - | - | - | - |
| 4096 | 3964.7 | 13.8 | - | - | - | - |
| 8192 | 5764.5 | 20.0 | - | - | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factconsolidation_mh_262k | - | - | - | - | - | - | - | - | - | - | 2938.3 | 49.4/56.2/151.4 | 100 |
| factconsolidation_mh_32k | - | - | - | - | - | - | - | - | - | - | 2884.4 | 45.2/50.5/56.3 | 100 |
| factconsolidation_mh_64k | - | - | - | - | - | - | - | - | - | - | 2926.9 | 45.8/51.3/57.2 | 100 |
| factconsolidation_mh_6k | - | - | - | - | - | - | - | - | - | - | 2791.4 | 36.0/45.6/177.0 | 100 |
| factconsolidation_sh_262k | - | - | - | - | - | - | - | - | - | - | 2948.9 | 38.9/50.3/118.9 | 100 |
| factconsolidation_sh_32k | - | - | - | - | - | - | - | - | - | - | 2864.9 | 36.6/51.0/61.5 | 100 |
| factconsolidation_sh_64k | - | - | - | - | - | - | - | - | - | - | 2927.4 | 37.7/52.1/62.7 | 100 |
| factconsolidation_sh_6k | - | - | - | - | - | - | - | - | - | - | 2785.6 | 34.1/40.9/42.9 | 100 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 1077.62 |
| CPU user/system (s) | 59.01 / 6.92 |
| CPU total (s) | 65.93 |
| Wall duration (s) | 88.79 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 761814 |
| Retrieval context tokens | 2306785 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
