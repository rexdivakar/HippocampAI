# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** A_controlled_retrieval
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** 88ddfb3b52921974ae694f04ce6fe99f4ec7180eed2a816e234401391a4b3839
- **Dataset SHA-256:** 10cc83ef1826b142
- **Dataset version / revision:** nfcorpus:test / 5c91b701293977517b97f3c517e953f128442dde5aacfa345a4f1e70f3c45b07
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** Dataset-specific BEIR upstream licenses (verify dataset card)
- **Samples:** 3633
- **Questions:** 323 (planned 323)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 38.9s

- **Ingestion:** 3633 records in 0.10s (37531.1 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.1525 | - | - |  |
| precision_at_k | 0.2186 | - | - |  |
| mrr | 0.5205 | 0.4693 | 0.5682 | 323 |
| ndcg_at_k | 0.3107 | 0.2770 | 0.3457 | 323 |
| complete_evidence_coverage_at_k | 0.0464 | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| document_recall_at_k | 0.1525 | - | - |  |
| turn_recall_at_k | 0.1525 | - | - |  |
| returned_evidence_recall_at_k | - | - | - |  |
| complete_returned_evidence_coverage_at_k | - | - | - |  |
| returned_evidence_scored_questions | 0.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 323.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 0.0000 | - | - |  |
| total_questions | 323.0000 | - | - |  |
| mean_context_tokens | 6124.5015 | - | - |  |
| latency_p50_ms | 118.4703 | 117.9726 | 118.8626 | 323 |
| latency_p95_ms | 123.6400 | 122.6446 | 124.9219 | 323 |
| latency_p99_ms | 135.8057 | 125.7078 | 248.7597 | 323 |
| latency_mean_ms | 120.0510 | - | - |  |
| latency_count | 323.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.0586 | 0.0415 | 0.0777 | 323 |
| hit_at_1 | 0.4427 | - | - |  |
| precision_at_1 | 0.4427 | - | - |  |
| ndcg_at_1 | 0.4427 | - | - |  |
| map_at_1 | 0.0586 | - | - |  |
| complete_evidence_coverage_at_1 | 0.0186 | 0.0062 | 0.0341 | 323 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| document_recall_at_1 | 0.0586 | 0.0415 | 0.0777 | 323 |
| turn_recall_at_1 | 0.0586 | 0.0415 | 0.0777 | 323 |
| returned_evidence_recall_at_1 | - | - | - |  |
| complete_returned_evidence_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.1204 | 0.0946 | 0.1448 | 323 |
| hit_at_5 | 0.6254 | - | - |  |
| precision_at_5 | 0.2811 | - | - |  |
| ndcg_at_5 | 0.3450 | - | - |  |
| map_at_5 | 0.1053 | - | - |  |
| complete_evidence_coverage_at_5 | 0.0402 | 0.0186 | 0.0650 | 323 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| document_recall_at_5 | 0.1204 | 0.0946 | 0.1448 | 323 |
| turn_recall_at_5 | 0.1204 | 0.0946 | 0.1448 | 323 |
| returned_evidence_recall_at_5 | - | - | - |  |
| complete_returned_evidence_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.1525 | 0.1253 | 0.1800 | 323 |
| hit_at_10 | 0.6904 | - | - |  |
| precision_at_10 | 0.2186 | - | - |  |
| ndcg_at_10 | 0.3107 | - | - |  |
| map_at_10 | 0.1202 | - | - |  |
| complete_evidence_coverage_at_10 | 0.0464 | 0.0248 | 0.0712 | 323 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| document_recall_at_10 | 0.1525 | 0.1253 | 0.1800 | 323 |
| turn_recall_at_10 | 0.1525 | 0.1253 | 0.1800 | 323 |
| returned_evidence_recall_at_10 | - | - | - |  |
| complete_returned_evidence_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.1775 | 0.1479 | 0.2049 | 323 |
| hit_at_20 | 0.7121 | - | - |  |
| precision_at_20 | 0.1567 | - | - |  |
| ndcg_at_20 | 0.2787 | - | - |  |
| map_at_20 | 0.1298 | - | - |  |
| complete_evidence_coverage_at_20 | 0.0526 | 0.0279 | 0.0774 | 323 |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| document_recall_at_20 | 0.1775 | 0.1479 | 0.2049 | 323 |
| turn_recall_at_20 | 0.1775 | 0.1479 | 0.2049 | 323 |
| returned_evidence_recall_at_20 | - | - | - |  |
| complete_returned_evidence_coverage_at_20 | - | - | - |  |
| metric_scored_questions | 323.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.059 | 0.443 | 0.443 | 0.059 | 0.019 | - | - |
| 5 | 0.120 | 0.625 | 0.345 | 0.105 | 0.040 | - | - |
| 10 | 0.153 | 0.690 | 0.311 | 0.120 | 0.046 | - | - |
| 20 | 0.178 | 0.712 | 0.279 | 0.130 | 0.053 | - | - |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.059 | 0.059 | - | - |
| 5 | 0.120 | 0.120 | - | - |
| 10 | 0.153 | 0.153 | - | - |
| 20 | 0.178 | 0.178 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.059 | 0.120 | 0.153 | 0.178 | 0.520 | 0.311 | 0.046 | - | - | - | 6124.5 | 118.5/123.6/135.8 | 323 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 552.53 |
| CPU user/system (s) | 38.57 / 0.29 |
| CPU total (s) | 38.86 |
| Wall duration (s) | 38.95 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | chars_div_4_estimate |
| Ingestion content tokens | 1443448 |
| Retrieval context tokens | 1978214 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
