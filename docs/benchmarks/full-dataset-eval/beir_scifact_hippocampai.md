# HippocampAI Quality Eval - beir

- **Result label:** adapted
- **Evaluation class:** Full-dataset retrieval evaluation
- **Fairness track:** B_native_memory_engine
- **Commit:** 08cf29576955 (dirty=False)
- **Config SHA-256:** b237f6e1afc9029f7f92656af5c83eaecec8b1a46bdb008422546cc155d39513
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
- **Duration:** 220.1s

- **Ingestion:** 5183 records in 137.50s (37.7 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 0.8044 | - | - |  |
| precision_at_k | 0.0907 | - | - |  |
| mrr | 0.6482 | 0.6010 | 0.6961 | 300 |
| ndcg_at_k | 0.6783 | 0.6341 | 0.7219 | 300 |
| complete_evidence_coverage_at_k | 0.7833 | - | - |  |
| session_recall_at_k | - | - | - |  |
| complete_session_coverage_at_k | - | - | - |  |
| document_recall_at_k | 0.8044 | - | - |  |
| turn_recall_at_k | 0.8044 | - | - |  |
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
| mean_context_tokens | 5302.8367 | - | - |  |
| latency_p50_ms | 54.2550 | 52.7803 | 55.7415 | 300 |
| latency_p95_ms | 72.0283 | 68.2480 | 73.9470 | 300 |
| latency_p99_ms | 129.7437 | 73.9697 | 934.4154 | 300 |
| latency_mean_ms | 245.2472 | - | - |  |
| latency_count | 300.0000 | - | - |  |
| mean_rerank_pairs | - | - | - |  |
| mean_rerank_calls | - | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.5405 | 0.4868 | 0.5969 | 300 |
| hit_at_1 | 0.5700 | - | - |  |
| precision_at_1 | 0.5700 | - | - |  |
| ndcg_at_1 | 0.5700 | - | - |  |
| map_at_1 | 0.5405 | - | - |  |
| complete_evidence_coverage_at_1 | 0.5233 | 0.4667 | 0.5833 | 300 |
| session_recall_at_1 | - | - | - |  |
| complete_session_coverage_at_1 | - | - | - |  |
| document_recall_at_1 | 0.5405 | 0.4868 | 0.5969 | 300 |
| turn_recall_at_1 | 0.5405 | 0.4868 | 0.5969 | 300 |
| returned_evidence_recall_at_1 | - | - | - |  |
| complete_returned_evidence_coverage_at_1 | - | - | - |  |
| recall_at_5 | 0.7343 | 0.6841 | 0.7796 | 300 |
| hit_at_5 | 0.7533 | - | - |  |
| precision_at_5 | 0.1620 | - | - |  |
| ndcg_at_5 | 0.6542 | - | - |  |
| map_at_5 | 0.6207 | - | - |  |
| complete_evidence_coverage_at_5 | 0.7100 | 0.6567 | 0.7600 | 300 |
| session_recall_at_5 | - | - | - |  |
| complete_session_coverage_at_5 | - | - | - |  |
| document_recall_at_5 | 0.7343 | 0.6841 | 0.7796 | 300 |
| turn_recall_at_5 | 0.7343 | 0.6841 | 0.7796 | 300 |
| returned_evidence_recall_at_5 | - | - | - |  |
| complete_returned_evidence_coverage_at_5 | - | - | - |  |
| recall_at_10 | 0.8044 | 0.7581 | 0.8474 | 300 |
| hit_at_10 | 0.8200 | - | - |  |
| precision_at_10 | 0.0907 | - | - |  |
| ndcg_at_10 | 0.6783 | - | - |  |
| map_at_10 | 0.6321 | - | - |  |
| complete_evidence_coverage_at_10 | 0.7833 | 0.7333 | 0.8267 | 300 |
| session_recall_at_10 | - | - | - |  |
| complete_session_coverage_at_10 | - | - | - |  |
| document_recall_at_10 | 0.8044 | 0.7581 | 0.8474 | 300 |
| turn_recall_at_10 | 0.8044 | 0.7581 | 0.8474 | 300 |
| returned_evidence_recall_at_10 | - | - | - |  |
| complete_returned_evidence_coverage_at_10 | - | - | - |  |
| recall_at_20 | 0.8602 | 0.8241 | 0.8956 | 300 |
| hit_at_20 | 0.8700 | - | - |  |
| precision_at_20 | 0.0485 | - | - |  |
| ndcg_at_20 | 0.6927 | - | - |  |
| map_at_20 | 0.6364 | - | - |  |
| complete_evidence_coverage_at_20 | 0.8467 | 0.8067 | 0.8867 | 300 |
| session_recall_at_20 | - | - | - |  |
| complete_session_coverage_at_20 | - | - | - |  |
| document_recall_at_20 | 0.8602 | 0.8241 | 0.8956 | 300 |
| turn_recall_at_20 | 0.8602 | 0.8241 | 0.8956 | 300 |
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
| 1 | 0.540 | 0.570 | 0.570 | 0.540 | 0.523 | - | - |
| 5 | 0.734 | 0.753 | 0.654 | 0.621 | 0.710 | - | - |
| 10 | 0.804 | 0.820 | 0.678 | 0.632 | 0.783 | - | - |
| 20 | 0.860 | 0.870 | 0.693 | 0.636 | 0.847 | - | - |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.540 | 0.540 | - | - |
| 5 | 0.734 | 0.734 | - | - |
| 10 | 0.804 | 0.804 | - | - |
| 20 | 0.860 | 0.860 | - | - |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95/P99 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beir | 0.540 | 0.734 | 0.804 | 0.860 | 0.648 | 0.678 | 0.783 | - | - | - | 5302.8 | 54.3/72.0/129.7 | 300 |

## Resources

| Metric | Value |
| --- | --- |
| Peak RSS (MB) | 769.03 |
| CPU user/system (s) | 129.18 / 26.03 |
| CPU total (s) | 155.21 |
| Wall duration (s) | 220.09 |

## Cost and token accounting

| Field | Value |
| --- | --- |
| Token counter | engine_embedding_tokenizer |
| Ingestion content tokens | 1737313 |
| Retrieval context tokens | 1590851 |
| QA answer tokens | 0 |
| Pricing status | provider_pricing_not_configured |
| Estimated total cost (USD) | - |

_Token totals are measured content/context/answer proxies. Cost is reported only when explicit per-million-token rates are configured; local hardware/amortized compute is not converted into a dollar claim._
