# HippocampAI Quality Eval - longmemeval

- **Result label:** adapted
- **Evaluation class:** full_certification
- **Fairness track:** B_native_memory_engine
- **Commit:** 6965dc825d84 (dirty=False)
- **Config SHA-256:** 179008802e8692d012c9d9c5d38944bb64cdcdc8539c6bfb0b78b659d48c570e
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **Dataset version / revision:** - / 98d7416c24c778c2fee6e6f3006e7a073259d48f
- **Embedding model / revision:** BAAI/bge-small-en-v1.5 / 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 500
- **Questions:** 500 (planned 500)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 376.5s

- **Ingestion:** 23867 records in 307.94s (77.5 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.9743 | - | - |  |
| precision_at_k | 0.1749 | - | - |  |
| mrr | 0.9271 | 0.9083 | 0.9475 | 470 |
| ndcg_at_k | 0.9267 | 0.9101 | 0.9437 | 470 |
| complete_evidence_coverage_at_k | 0.9596 | - | - |  |
| session_recall_at_k | 0.9705 | - | - |  |
| complete_session_coverage_at_k | 0.9468 | - | - |  |
| document_recall_at_k | 0.9739 | - | - |  |
| turn_recall_at_k | 0.9743 | - | - |  |
| returned_evidence_recall_at_k | 0.7328 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.6362 | - | - |  |
| returned_evidence_scored_questions | 470.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 470.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 470.0000 | - | - |  |
| total_questions | 500.0000 | - | - |  |
| mean_context_tokens | 4216.6300 | - | - |  |
| latency_p50_ms | 91.3221 | 88.2793 | 93.7534 | 500 |
| latency_p95_ms | 139.0820 | 133.5266 | 159.9119 | 500 |
| latency_mean_ms | 96.5409 | - | - |  |
| latency_count | 500.0000 | - | - |  |
| mean_rerank_pairs | 25.0640 | - | - |  |
| mean_rerank_calls | 1.4020 | - | - |  |
| rerank_skipped_questions | 1.0000 | - | - |  |
| recall_at_1 | 0.5878 | 0.5582 | 0.6180 | 470 |
| hit_at_1 | 0.8915 | - | - |  |
| precision_at_1 | 0.8915 | - | - |  |
| ndcg_at_1 | 0.8915 | - | - |  |
| map_at_1 | 0.5866 | - | - |  |
| complete_evidence_coverage_at_1 | 0.3234 | 0.2809 | 0.3681 | 470 |
| session_recall_at_1 | 0.5813 | 0.5515 | 0.6105 | 470 |
| complete_session_coverage_at_1 | 0.3128 | 0.2702 | 0.3553 | 470 |
| document_recall_at_1 | 0.5866 | 0.5566 | 0.6174 | 470 |
| turn_recall_at_1 | 0.5878 | 0.5582 | 0.6180 | 470 |
| returned_evidence_recall_at_1 | 0.4339 | 0.4040 | 0.4670 | 470 |
| complete_returned_evidence_coverage_at_1 | 0.1957 | 0.1617 | 0.2319 | 470 |
| recall_at_5 | 0.9512 | 0.9346 | 0.9653 | 470 |
| hit_at_5 | 0.9809 | - | - |  |
| precision_at_5 | 0.3357 | - | - |  |
| ndcg_at_5 | 0.9166 | - | - |  |
| map_at_5 | 0.8904 | - | - |  |
| complete_evidence_coverage_at_5 | 0.9085 | 0.8809 | 0.9340 | 470 |
| session_recall_at_5 | 0.9451 | 0.9274 | 0.9605 | 470 |
| complete_session_coverage_at_5 | 0.8915 | 0.8617 | 0.9191 | 470 |
| document_recall_at_5 | 0.9510 | 0.9348 | 0.9655 | 470 |
| turn_recall_at_5 | 0.9512 | 0.9346 | 0.9653 | 470 |
| returned_evidence_recall_at_5 | 0.7202 | 0.6842 | 0.7534 | 470 |
| complete_returned_evidence_coverage_at_5 | 0.6191 | 0.5766 | 0.6596 | 470 |
| recall_at_10 | 0.9743 | 0.9600 | 0.9862 | 470 |
| hit_at_10 | 0.9851 | - | - |  |
| precision_at_10 | 0.1749 | - | - |  |
| ndcg_at_10 | 0.9267 | - | - |  |
| map_at_10 | 0.8998 | - | - |  |
| complete_evidence_coverage_at_10 | 0.9596 | 0.9404 | 0.9766 | 470 |
| session_recall_at_10 | 0.9705 | 0.9561 | 0.9826 | 470 |
| complete_session_coverage_at_10 | 0.9468 | 0.9255 | 0.9660 | 470 |
| document_recall_at_10 | 0.9739 | 0.9596 | 0.9856 | 470 |
| turn_recall_at_10 | 0.9743 | 0.9600 | 0.9862 | 470 |
| returned_evidence_recall_at_10 | 0.7328 | 0.6962 | 0.7657 | 470 |
| complete_returned_evidence_coverage_at_10 | 0.6362 | 0.5936 | 0.6766 | 470 |
| recall_at_20 | 0.9914 | 0.9833 | 0.9982 | 470 |
| hit_at_20 | 0.9936 | - | - |  |
| precision_at_20 | 0.0893 | - | - |  |
| ndcg_at_20 | 0.9322 | - | - |  |
| map_at_20 | 0.9023 | - | - |  |
| complete_evidence_coverage_at_20 | 0.9872 | 0.9745 | 0.9979 | 470 |
| session_recall_at_20 | 0.9901 | 0.9823 | 0.9970 | 470 |
| complete_session_coverage_at_20 | 0.9809 | 0.9681 | 0.9936 | 470 |
| document_recall_at_20 | 0.9913 | 0.9833 | 0.9982 | 470 |
| turn_recall_at_20 | 0.9914 | 0.9833 | 0.9982 | 470 |
| returned_evidence_recall_at_20 | 0.7396 | 0.7010 | 0.7721 | 470 |
| complete_returned_evidence_coverage_at_20 | 0.6426 | 0.5979 | 0.6809 | 470 |
| metric_scored_questions | 470.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.588 | 0.891 | 0.891 | 0.587 | 0.323 | 0.581 | 0.313 |
| 5 | 0.951 | 0.981 | 0.917 | 0.890 | 0.909 | 0.945 | 0.891 |
| 10 | 0.974 | 0.985 | 0.927 | 0.900 | 0.960 | 0.970 | 0.947 |
| 20 | 0.991 | 0.994 | 0.932 | 0.902 | 0.987 | 0.990 | 0.981 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.587 | 0.588 | 0.434 | 0.196 |
| 5 | 0.951 | 0.951 | 0.720 | 0.619 |
| 10 | 0.974 | 0.974 | 0.733 | 0.636 |
| 20 | 0.991 | 0.991 | 0.740 | 0.643 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 435.8 | 1.0 | 0.582 | 0.584 | 0.432 | 0.194 |
| 1024 | 878.7 | 2.1 | 0.842 | 0.843 | 0.650 | 0.543 |
| 2048 | 1889.3 | 4.5 | 0.938 | 0.938 | 0.711 | 0.613 |
| 4096 | 3942.7 | 9.4 | 0.974 | 0.974 | 0.733 | 0.636 |
| 8192 | 7982.2 | 19.2 | 0.991 | 0.991 | 0.740 | 0.643 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| knowledge-update | 0.493 | 0.986 | 0.993 | 1.000 | 0.986 | 0.977 | 0.986 | 0.986 | - | - | 4189.8 | 91.0/114.4 | 78 |
| multi-session | 0.391 | 0.910 | 0.963 | 0.994 | 0.936 | 0.913 | 0.926 | 0.909 | - | - | 4211.3 | 84.2/122.1 | 133 |
| single-session-assistant | 0.982 | 1.000 | 1.000 | 1.000 | 0.991 | 0.993 | 1.000 | 1.000 | - | - | 4177.5 | 130.2/214.0 | 56 |
| single-session-preference | 0.600 | 0.967 | 0.967 | 1.000 | 0.733 | 0.792 | 0.967 | 0.967 | - | - | 4386.7 | 102.6/140.9 | 30 |
| single-session-user | 0.891 | 0.984 | 0.984 | 0.984 | 0.928 | 0.942 | 0.984 | 0.984 | - | - | 4196.7 | 71.3/94.1 | 70 |
| temporal-reasoning | 0.500 | 0.929 | 0.959 | 0.982 | 0.902 | 0.907 | 0.945 | 0.913 | - | - | 4226.3 | 95.7/122.8 | 133 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 2594.00 |
| CPU user/system (s) | 236.00 / 39.02 |
| CPU total (s) | 275.03 |
| Wall duration (s) | 376.50 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 58691925 |
| Retrieval context tokens | 2108315 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
