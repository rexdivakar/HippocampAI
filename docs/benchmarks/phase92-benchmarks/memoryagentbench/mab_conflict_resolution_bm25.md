# HippocampAI Quality Eval - memoryagentbench

- **Result label:** adapted
- **Evaluation class:** diagnostic_ablation
- **Fairness track:** A_controlled_retrieval
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** b19d2476666ab6de56c5bb0d022a2882f2bc26d0bf9ed11a3f33d6ff3a5d9f8b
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
- **Duration:** 8.5s

- **Ingestion:** 2602 records in 0.07s (38261.0 records/s)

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
| mean_context_tokens | 3004.3387 | - | - |  |
| latency_p50_ms | 5.1354 | 3.6809 | 6.5403 | 800 |
| latency_p95_ms | 29.6189 | 29.3859 | 29.9625 | 800 |
| latency_p99_ms | 30.9690 | 30.4631 | 31.5674 | 800 |
| latency_mean_ms | 9.9927 | - | - |  |
| latency_count | 800.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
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
| 512 | 305.1 | 1.0 | - | - | - | - |
| 1024 | 903.7 | 3.0 | - | - | - | - |
| 2048 | 1811.2 | 6.0 | - | - | - | - |
| 4096 | 3901.3 | 13.0 | - | - | - | - |
| 8192 | 5973.8 | 19.9 | - | - | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factconsolidation_mh_262k | - | - | - | - | - | - | - | - | - | - | 3016.6 | 29.2/30.7/31.7 | 100 |
| factconsolidation_mh_32k | - | - | - | - | - | - | - | - | - | - | 3005.0 | 3.4/3.8/4.2 | 100 |
| factconsolidation_mh_64k | - | - | - | - | - | - | - | - | - | - | 3013.0 | 6.9/7.6/8.1 | 100 |
| factconsolidation_mh_6k | - | - | - | - | - | - | - | - | - | - | 2995.5 | 0.6/0.8/0.9 | 100 |
| factconsolidation_sh_262k | - | - | - | - | - | - | - | - | - | - | 3015.9 | 28.4/30.5/34.4 | 100 |
| factconsolidation_sh_32k | - | - | - | - | - | - | - | - | - | - | 3009.9 | 3.4/3.7/3.8 | 100 |
| factconsolidation_sh_64k | - | - | - | - | - | - | - | - | - | - | 3010.2 | 6.8/8.4/14.5 | 100 |
| factconsolidation_sh_6k | - | - | - | - | - | - | - | - | - | - | 2968.6 | 0.6/0.8/0.9 | 100 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 610.86 |
| CPU user/system (s) | 8.09 / 0.26 |
| CPU total (s) | 8.36 |
| Wall duration (s) | 8.51 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | chars_div_4_estimate |
| Ingestion content tokens | 781386 |
| Retrieval context tokens | 2403471 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
