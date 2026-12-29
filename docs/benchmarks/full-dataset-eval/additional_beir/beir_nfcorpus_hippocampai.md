# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** eab43cf4b767700b0ef10faadffb09b50f2a075644d9ee2ee9ecc7cb374655ea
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
- **Duration:** 145.2s

- **Ingestion:** 3633 records in 95.81s (37.9 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.1567 | - | - |  |
| precision_at_k | 0.2297 | - | - |  |
| mrr | 0.5487 | 0.4966 | 0.5969 | 323 |
| ndcg_at_k | 0.3220 | 0.2875 | 0.3579 | 323 |
| complete_evidence_coverage_at_k | 0.0495 | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| document_recall_at_k | 0.1567 | - | - |  |
| turn_recall_at_k | 0.1567 | - | - |  |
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
| mean_context_tokens | 4956.9071 | - | - |  |
| latency_p50_ms | 40.0927 | 36.0415 | 42.0198 | 323 |
| latency_p95_ms | 59.4654 | 56.7473 | 101.2762 | 323 |
| latency_p99_ms | 142.5928 | 102.7820 | 362.2322 | 323 |
| latency_mean_ms | 126.8045 | - | - |  |
| latency_count | 323.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.0545 | 0.0381 | 0.0722 | 323 |
| hit_at_1 | 0.4706 | - | - |  |
| precision_at_1 | 0.4706 | - | - |  |
| ndcg_at_1 | 0.4706 | - | - |  |
| map_at_1 | 0.0545 | - | - |  |
| complete_evidence_coverage_at_1 | 0.0155 | 0.0031 | 0.0310 | 323 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| document_recall_at_1 | 0.0545 | 0.0381 | 0.0722 | 323 |
| turn_recall_at_1 | 0.0545 | 0.0381 | 0.0722 | 323 |
| returned_evidence_recall_at_1 | - | - | - |  |
| complete_returned_evidence_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.1215 | 0.0978 | 0.1465 | 323 |
| hit_at_5 | 0.6471 | - | - |  |
| precision_at_5 | 0.2985 | - | - |  |
| ndcg_at_5 | 0.3610 | - | - |  |
| map_at_5 | 0.1037 | - | - |  |
| complete_evidence_coverage_at_5 | 0.0372 | 0.0186 | 0.0619 | 323 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| document_recall_at_5 | 0.1215 | 0.0978 | 0.1465 | 323 |
| turn_recall_at_5 | 0.1215 | 0.0978 | 0.1465 | 323 |
| returned_evidence_recall_at_5 | - | - | - |  |
| complete_returned_evidence_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.1567 | 0.1282 | 0.1824 | 323 |
| hit_at_10 | 0.6935 | - | - |  |
| precision_at_10 | 0.2297 | - | - |  |
| ndcg_at_10 | 0.3220 | - | - |  |
| map_at_10 | 0.1195 | - | - |  |
| complete_evidence_coverage_at_10 | 0.0495 | 0.0279 | 0.0743 | 323 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| document_recall_at_10 | 0.1567 | 0.1282 | 0.1824 | 323 |
| turn_recall_at_10 | 0.1567 | 0.1282 | 0.1824 | 323 |
| returned_evidence_recall_at_10 | - | - | - |  |
| complete_returned_evidence_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.1812 | 0.1528 | 0.2082 | 323 |
| hit_at_20 | 0.7307 | - | - |  |
| precision_at_20 | 0.1608 | - | - |  |
| ndcg_at_20 | 0.2851 | - | - |  |
| map_at_20 | 0.1292 | - | - |  |
| complete_evidence_coverage_at_20 | 0.0557 | 0.0310 | 0.0836 | 323 |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| document_recall_at_20 | 0.1812 | 0.1528 | 0.2082 | 323 |
| turn_recall_at_20 | 0.1812 | 0.1528 | 0.2082 | 323 |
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
| 1 | 0.055 | 0.471 | 0.471 | 0.055 | 0.015 | - | - |
| 5 | 0.121 | 0.647 | 0.361 | 0.104 | 0.037 | - | - |
| 10 | 0.157 | 0.693 | 0.322 | 0.119 | 0.050 | - | - |
| 20 | 0.181 | 0.731 | 0.285 | 0.129 | 0.056 | - | - |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.055 | 0.055 | - | - |
| 5 | 0.121 | 0.121 | - | - |
| 10 | 0.157 | 0.157 | - | - |
| 20 | 0.181 | 0.181 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.055 | 0.121 | 0.157 | 0.181 | 0.549 | 0.322 | 0.050 | - | - | - | 4956.9 | 40.1/59.5/142.6 | 323 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 765.84 |
| CPU user/system (s) | 80.05 / 18.75 |
| CPU total (s) | 98.81 |
| Wall duration (s) | 145.25 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 1291082 |
| Retrieval context tokens | 1601081 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
