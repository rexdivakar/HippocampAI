# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Evaluation class:** full_certification
- **Fairness track:** A_controlled_retrieval
- **Commit:** f2def73a72b8 (dirty=False)
- **Config SHA-256:** a4fb1ba91a74d81215fabc865b6290bafba235268e2d3c164ce6b7c69a96e387
- **Dataset SHA-256:** dec31c8182f3d744
- **Dataset version / revision:** scifact:test / d4122f4dcf2482626289535fe1f7d1fa7a0ef6467e88781dc39b6631d122f2fa
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** Dataset-specific BEIR upstream licenses (verify dataset card)
- **Samples:** 5183
- **Questions:** 300 (planned 300)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 52.5s

- **Ingestion:** 5183 records in 0.13s (39616.4 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.7849 | - | - |  |
| precision_at_k | 0.0870 | - | - |  |
| mrr | 0.6325 | 0.5826 | 0.6779 | 300 |
| ndcg_at_k | 0.6645 | 0.6179 | 0.7070 | 300 |
| complete_evidence_coverage_at_k | 0.7667 | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| document_recall_at_k | 0.7849 | - | - |  |
| turn_recall_at_k | 0.7849 | - | - |  |
| returned_evidence_recall_at_k | - | - | - |  |
| complete_returned_evidence_coverage_at_k | - | - | - |  |
| returned_evidence_scored_questions | 0.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 300.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 0.0000 | - | - |  |
| total_questions | 300.0000 | - | - |  |
| mean_context_tokens | 7908.8600 | - | - |  |
| latency_p50_ms | 169.2891 | 168.6176 | 169.8709 | 300 |
| latency_p95_ms | 184.1452 | 176.4492 | 290.5094 | 300 |
| latency_p99_ms | 300.3114 | 292.0109 | 306.8715 | 300 |
| latency_mean_ms | 174.3912 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.5248 | 0.4693 | 0.5780 | 300 |
| hit_at_1 | 0.5433 | - | - |  |
| precision_at_1 | 0.5433 | - | - |  |
| ndcg_at_1 | 0.5433 | - | - |  |
| map_at_1 | 0.5248 | - | - |  |
| complete_evidence_coverage_at_1 | 0.5133 | 0.4567 | 0.5667 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| document_recall_at_1 | 0.5248 | 0.4693 | 0.5780 | 300 |
| turn_recall_at_1 | 0.5248 | 0.4693 | 0.5780 | 300 |
| returned_evidence_recall_at_1 | - | - | - |  |
| complete_returned_evidence_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7226 | 0.6697 | 0.7712 | 300 |
| hit_at_5 | 0.7433 | - | - |  |
| precision_at_5 | 0.1560 | - | - |  |
| ndcg_at_5 | 0.6422 | - | - |  |
| map_at_5 | 0.6096 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7000 | 0.6433 | 0.7500 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| document_recall_at_5 | 0.7226 | 0.6697 | 0.7712 | 300 |
| turn_recall_at_5 | 0.7226 | 0.6697 | 0.7712 | 300 |
| returned_evidence_recall_at_5 | - | - | - |  |
| complete_returned_evidence_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.7849 | 0.7375 | 0.8288 | 300 |
| hit_at_10 | 0.8033 | - | - |  |
| precision_at_10 | 0.0870 | - | - |  |
| ndcg_at_10 | 0.6645 | - | - |  |
| map_at_10 | 0.6202 | - | - |  |
| complete_evidence_coverage_at_10 | 0.7667 | 0.7167 | 0.8133 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| document_recall_at_10 | 0.7849 | 0.7375 | 0.8288 | 300 |
| turn_recall_at_10 | 0.7849 | 0.7375 | 0.8288 | 300 |
| returned_evidence_recall_at_10 | - | - | - |  |
| complete_returned_evidence_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8259 | 0.7819 | 0.8642 | 300 |
| hit_at_20 | 0.8433 | - | - |  |
| precision_at_20 | 0.0460 | - | - |  |
| ndcg_at_20 | 0.6754 | - | - |  |
| map_at_20 | 0.6235 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8067 | 0.7600 | 0.8467 | 300 |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| document_recall_at_20 | 0.8259 | 0.7819 | 0.8642 | 300 |
| turn_recall_at_20 | 0.8259 | 0.7819 | 0.8642 | 300 |
| returned_evidence_recall_at_20 | - | - | - |  |
| complete_returned_evidence_coverage_at_20 | - | - | - |  |
| metric_scored_questions | 300.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.525 | 0.543 | 0.543 | 0.525 | 0.513 | - | - |
| 5 | 0.723 | 0.743 | 0.642 | 0.610 | 0.700 | - | - |
| 10 | 0.785 | 0.803 | 0.664 | 0.620 | 0.767 | - | - |
| 20 | 0.826 | 0.843 | 0.675 | 0.623 | 0.807 | - | - |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.525 | 0.525 | - | - |
| 5 | 0.723 | 0.723 | - | - |
| 10 | 0.785 | 0.785 | - | - |
| 20 | 0.826 | 0.826 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.525 | 0.723 | 0.785 | 0.826 | 0.633 | 0.664 | 0.767 | - | - | - | 7908.9 | 169.3/184.1/300.3 | 300 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 579.95 |
| CPU user/system (s) | 51.70 / 0.57 |
| CPU total (s) | 52.28 |
| Wall duration (s) | 52.51 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | chars_div_4_estimate |
| Ingestion content tokens | 1940904 |
| Retrieval context tokens | 2372658 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
