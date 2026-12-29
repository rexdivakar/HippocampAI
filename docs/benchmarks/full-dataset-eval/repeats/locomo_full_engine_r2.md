# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** ce9166e133283ecf3bf7a7cad7f93fbcda1726bda3e10051c9724c92ca7d0b71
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
- **Duration:** 106.8s

- **Ingestion:** 5882 records in 22.43s (262.2 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6652 | - | - |  |
| precision_at_k | 0.0824 | - | - |  |
| mrr | 0.5566 | 0.5382 | 0.5756 | 1973 |
| ndcg_at_k | 0.5634 | 0.5457 | 0.5820 | 1973 |
| complete_evidence_coverage_at_k | 0.6178 | - | - |  |
| session_recall_at_k | 0.8893 | - | - |  |
| complete_session_coverage_at_k | 0.8469 | - | - |  |
| document_recall_at_k | 0.6652 | - | - |  |
| turn_recall_at_k | 0.6652 | - | - |  |
| returned_evidence_recall_at_k | 0.6652 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6178 | - | - |  |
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
| mean_context_tokens | 495.6913 | - | - |  |
| latency_p50_ms | 33.6298 | 32.5350 | 34.7408 | 1986 |
| latency_p95_ms | 46.7767 | 44.4174 | 52.6743 | 1986 |
| latency_p99_ms | 79.7841 | 74.7522 | 95.5888 | 1986 |
| latency_mean_ms | 36.1760 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 26.3484 | - | - |  |
| mean_rerank_calls | 1.4602 | - | - |  |
| rerank_skipped_questions | 2.0000 | - | - |  |
| recall_at_1 | 0.4183 | 0.3977 | 0.4385 | 1973 |
| hit_at_1 | 0.4683 | - | - |  |
| precision_at_1 | 0.4683 | - | - |  |
| ndcg_at_1 | 0.4683 | - | - |  |
| map_at_1 | 0.4183 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3842 | 0.3624 | 0.4045 | 1973 |
| session_recall_at_1 | 0.6989 | 0.6793 | 0.7174 | 1973 |
| complete_session_coverage_at_1 | 0.6559 | 0.6356 | 0.6766 | 1973 |
| document_recall_at_1 | 0.4183 | 0.3977 | 0.4385 | 1973 |
| turn_recall_at_1 | 0.4183 | 0.3977 | 0.4385 | 1973 |
| returned_evidence_recall_at_1 | 0.4183 | 0.3977 | 0.4385 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3842 | 0.3624 | 0.4045 | 1973 |
| recall_at_5 | 0.6188 | 0.5984 | 0.6381 | 1973 |
| hit_at_5 | 0.6741 | - | - |  |
| precision_at_5 | 0.1492 | - | - |  |
| ndcg_at_5 | 0.5472 | - | - |  |
| map_at_5 | 0.5074 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5758 | 0.5540 | 0.5981 | 1973 |
| session_recall_at_5 | 0.8403 | 0.8257 | 0.8545 | 1973 |
| complete_session_coverage_at_5 | 0.7962 | 0.7790 | 0.8135 | 1973 |
| document_recall_at_5 | 0.6188 | 0.5984 | 0.6381 | 1973 |
| turn_recall_at_5 | 0.6188 | 0.5984 | 0.6381 | 1973 |
| returned_evidence_recall_at_5 | 0.6188 | 0.5984 | 0.6381 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5758 | 0.5540 | 0.5981 | 1973 |
| recall_at_10 | 0.6652 | 0.6453 | 0.6844 | 1973 |
| hit_at_10 | 0.7207 | - | - |  |
| precision_at_10 | 0.0824 | - | - |  |
| ndcg_at_10 | 0.5634 | - | - |  |
| map_at_10 | 0.5156 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6178 | 0.5955 | 0.6391 | 1973 |
| session_recall_at_10 | 0.8893 | 0.8766 | 0.9015 | 1973 |
| complete_session_coverage_at_10 | 0.8469 | 0.8307 | 0.8621 | 1973 |
| document_recall_at_10 | 0.6652 | 0.6453 | 0.6844 | 1973 |
| turn_recall_at_10 | 0.6652 | 0.6453 | 0.6844 | 1973 |
| returned_evidence_recall_at_10 | 0.6652 | 0.6453 | 0.6844 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6178 | 0.5955 | 0.6391 | 1973 |
| recall_at_20 | 0.6916 | 0.6718 | 0.7100 | 1973 |
| hit_at_20 | 0.7461 | - | - |  |
| precision_at_20 | 0.0436 | - | - |  |
| ndcg_at_20 | 0.5710 | - | - |  |
| map_at_20 | 0.5181 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6406 | 0.6173 | 0.6614 | 1973 |
| session_recall_at_20 | 0.9375 | 0.9276 | 0.9461 | 1973 |
| complete_session_coverage_at_20 | 0.9042 | 0.8905 | 0.9169 | 1973 |
| document_recall_at_20 | 0.6916 | 0.6718 | 0.7100 | 1973 |
| turn_recall_at_20 | 0.6916 | 0.6718 | 0.7100 | 1973 |
| returned_evidence_recall_at_20 | 0.6916 | 0.6718 | 0.7100 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6406 | 0.6173 | 0.6614 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.418 | 0.468 | 0.468 | 0.418 | 0.384 | 0.699 | 0.656 |
| 5 | 0.619 | 0.674 | 0.547 | 0.507 | 0.576 | 0.840 | 0.796 |
| 10 | 0.665 | 0.721 | 0.563 | 0.516 | 0.618 | 0.889 | 0.847 |
| 20 | 0.692 | 0.746 | 0.571 | 0.518 | 0.641 | 0.938 | 0.904 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.418 | 0.418 | 0.418 | 0.384 |
| 5 | 0.619 | 0.619 | 0.619 | 0.576 |
| 10 | 0.665 | 0.665 | 0.665 | 0.618 |
| 20 | 0.692 | 0.692 | 0.692 | 0.641 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.4 | 10.7 | 0.663 | 0.663 | 0.663 | 0.617 |
| 1024 | 890.8 | 19.3 | 0.690 | 0.690 | 0.690 | 0.640 |
| 2048 | 930.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |
| 4096 | 930.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |
| 8192 | 930.9 | 20.0 | 0.692 | 0.692 | 0.692 | 0.641 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.365 | 0.590 | 0.649 | 0.692 | 0.463 | 0.507 | 0.641 | 0.944 | - | - | 480.0 | 36.2/42.6/64.8 | 446 |
| multi_hop | 0.149 | 0.365 | 0.432 | 0.482 | 0.501 | 0.387 | 0.201 | 0.421 | - | - | 509.3 | 37.9/69.2/121.5 | 282 |
| open_domain | 0.158 | 0.319 | 0.350 | 0.363 | 0.295 | 0.282 | 0.270 | 0.506 | - | - | 458.6 | 39.3/56.4/134.0 | 96 |
| single_hop | 0.521 | 0.724 | 0.757 | 0.767 | 0.622 | 0.649 | 0.745 | 0.951 | - | - | 508.7 | 30.9/45.7/75.2 | 841 |
| temporal | 0.529 | 0.687 | 0.738 | 0.766 | 0.636 | 0.647 | 0.709 | 0.903 | - | - | 482.6 | 31.9/55.6/142.4 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 964.28 |
| CPU user/system (s) | 58.41 / 10.77 |
| CPU total (s) | 69.18 |
| Wall duration (s) | 106.84 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 276726 |
| Retrieval context tokens | 984443 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
