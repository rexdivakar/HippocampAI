# HippocampAI Quality Eval - locomo

- **Result label:** adapted
- **Evaluation class:** full_certification
- **Fairness track:** B_native_memory_engine
- **Commit:** 6965dc825d84 (dirty=False)
- **Config SHA-256:** 8255acf990f09f8962296aa7d0eb0c66bc762e667bfaa6db4602dab3e81d7dcd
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
- **Duration:** 156.2s

- **Ingestion:** 5882 records in 24.14s (243.7 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.6618 | - | - |  |
| precision_at_k | 0.0821 | - | - |  |
| mrr | 0.5523 | 0.5326 | 0.5716 | 1973 |
| ndcg_at_k | 0.5593 | 0.5413 | 0.5774 | 1973 |
| complete_evidence_coverage_at_k | 0.6148 | - | - |  |
| session_recall_at_k | 0.8915 | - | - |  |
| complete_session_coverage_at_k | 0.8495 | - | - |  |
| document_recall_at_k | 0.6618 | - | - |  |
| turn_recall_at_k | 0.6618 | - | - |  |
| returned_evidence_recall_at_k | 0.6618 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6148 | - | - |  |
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
| mean_context_tokens | 495.6626 | - | - |  |
| latency_p50_ms | 56.8984 | 55.2300 | 58.4366 | 1986 |
| latency_p95_ms | 75.6098 | 72.4473 | 84.8441 | 1986 |
| latency_mean_ms | 59.8711 | - | - |  |
| latency_count | 1986.0000 | - | - |  |
| mean_rerank_pairs | 26.4149 | - | - |  |
| mean_rerank_calls | 1.4658 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.4148 | 0.3934 | 0.4353 | 1973 |
| hit_at_1 | 0.4648 | - | - |  |
| precision_at_1 | 0.4648 | - | - |  |
| ndcg_at_1 | 0.4648 | - | - |  |
| map_at_1 | 0.4148 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3806 | 0.3594 | 0.4014 | 1973 |
| session_recall_at_1 | 0.6983 | 0.6796 | 0.7169 | 1973 |
| complete_session_coverage_at_1 | 0.6559 | 0.6346 | 0.6766 | 1973 |
| document_recall_at_1 | 0.4148 | 0.3934 | 0.4353 | 1973 |
| turn_recall_at_1 | 0.4148 | 0.3934 | 0.4353 | 1973 |
| returned_evidence_recall_at_1 | 0.4148 | 0.3934 | 0.4353 | 1973 |
| complete_returned_evidence_coverage_at_1 | 0.3806 | 0.3594 | 0.4014 | 1973 |
| recall_at_5 | 0.6117 | 0.5906 | 0.6318 | 1973 |
| hit_at_5 | 0.6675 | - | - |  |
| precision_at_5 | 0.1483 | - | - |  |
| ndcg_at_5 | 0.5420 | - | - |  |
| map_at_5 | 0.5027 | - | - |  |
| complete_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5895 | 1973 |
| session_recall_at_5 | 0.8439 | 0.8291 | 0.8577 | 1973 |
| complete_session_coverage_at_5 | 0.7998 | 0.7826 | 0.8170 | 1973 |
| document_recall_at_5 | 0.6117 | 0.5906 | 0.6318 | 1973 |
| turn_recall_at_5 | 0.6117 | 0.5906 | 0.6318 | 1973 |
| returned_evidence_recall_at_5 | 0.6117 | 0.5906 | 0.6318 | 1973 |
| complete_returned_evidence_coverage_at_5 | 0.5682 | 0.5464 | 0.5895 | 1973 |
| recall_at_10 | 0.6618 | 0.6415 | 0.6813 | 1973 |
| hit_at_10 | 0.7162 | - | - |  |
| precision_at_10 | 0.0821 | - | - |  |
| ndcg_at_10 | 0.5593 | - | - |  |
| map_at_10 | 0.5113 | - | - |  |
| complete_evidence_coverage_at_10 | 0.6148 | 0.5930 | 0.6366 | 1973 |
| session_recall_at_10 | 0.8915 | 0.8794 | 0.9032 | 1973 |
| complete_session_coverage_at_10 | 0.8495 | 0.8343 | 0.8647 | 1973 |
| document_recall_at_10 | 0.6618 | 0.6415 | 0.6813 | 1973 |
| turn_recall_at_10 | 0.6618 | 0.6415 | 0.6813 | 1973 |
| returned_evidence_recall_at_10 | 0.6618 | 0.6415 | 0.6813 | 1973 |
| complete_returned_evidence_coverage_at_10 | 0.6148 | 0.5930 | 0.6366 | 1973 |
| recall_at_20 | 0.6894 | 0.6697 | 0.7076 | 1973 |
| hit_at_20 | 0.7435 | - | - |  |
| precision_at_20 | 0.0436 | - | - |  |
| ndcg_at_20 | 0.5672 | - | - |  |
| map_at_20 | 0.5139 | - | - |  |
| complete_evidence_coverage_at_20 | 0.6381 | 0.6158 | 0.6584 | 1973 |
| session_recall_at_20 | 0.9409 | 0.9316 | 0.9497 | 1973 |
| complete_session_coverage_at_20 | 0.9078 | 0.8946 | 0.9199 | 1973 |
| document_recall_at_20 | 0.6894 | 0.6697 | 0.7076 | 1973 |
| turn_recall_at_20 | 0.6894 | 0.6697 | 0.7076 | 1973 |
| returned_evidence_recall_at_20 | 0.6894 | 0.6697 | 0.7076 | 1973 |
| complete_returned_evidence_coverage_at_20 | 0.6381 | 0.6158 | 0.6584 | 1973 |
| metric_scored_questions | 1973.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.415 | 0.465 | 0.465 | 0.415 | 0.381 | 0.698 | 0.656 |
| 5 | 0.612 | 0.668 | 0.542 | 0.503 | 0.568 | 0.844 | 0.800 |
| 10 | 0.662 | 0.716 | 0.559 | 0.511 | 0.615 | 0.891 | 0.849 |
| 20 | 0.689 | 0.744 | 0.567 | 0.514 | 0.638 | 0.941 | 0.908 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.415 | 0.415 | 0.415 | 0.381 |
| 5 | 0.612 | 0.612 | 0.612 | 0.568 |
| 10 | 0.662 | 0.662 | 0.662 | 0.615 |
| 20 | 0.689 | 0.689 | 0.689 | 0.638 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 501.3 | 10.8 | 0.660 | 0.660 | 0.660 | 0.614 |
| 1024 | 891.1 | 19.3 | 0.686 | 0.686 | 0.686 | 0.636 |
| 2048 | 931.2 | 20.0 | 0.689 | 0.689 | 0.689 | 0.638 |
| 4096 | 931.2 | 20.0 | 0.689 | 0.689 | 0.689 | 0.638 |
| 8192 | 931.2 | 20.0 | 0.689 | 0.689 | 0.689 | 0.638 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.358 | 0.580 | 0.643 | 0.684 | 0.457 | 0.500 | 0.637 | 0.942 | - | - | 479.8 | 60.0/69.5 | 446 |
| multi_hop | 0.149 | 0.371 | 0.429 | 0.485 | 0.502 | 0.386 | 0.198 | 0.435 | - | - | 510.2 | 61.5/111.2 | 282 |
| open_domain | 0.158 | 0.308 | 0.350 | 0.363 | 0.296 | 0.282 | 0.270 | 0.506 | - | - | 458.6 | 64.0/119.3 | 96 |
| single_hop | 0.514 | 0.708 | 0.749 | 0.762 | 0.613 | 0.641 | 0.738 | 0.955 | - | - | 508.3 | 53.5/70.1 | 841 |
| temporal | 0.537 | 0.698 | 0.747 | 0.774 | 0.642 | 0.655 | 0.719 | 0.900 | - | - | 483.1 | 53.0/78.4 | 321 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 691.00 |
| CPU user/system (s) | 76.73 / 14.30 |
| CPU total (s) | 91.03 |
| Wall duration (s) | 156.19 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 276726 |
| Retrieval context tokens | 984386 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
