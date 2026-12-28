# HippocampAI Quality Eval - longmemeval

- **Result label:** preliminary
- **Fairness track:** B_native_memory_engine
- **Commit:** 66fa60456ae3 (dirty=False)
- **Dataset SHA-256:** d6f21ea9d60a0d56
- **License:** MIT (see upstream repository and HuggingFace dataset card)
- **Samples:** 10
- **Questions:** 10 (planned 10)
- **k / cutoffs:** 10 / [1, 5, 10, 20]
- **Ranking protocol:** shared_depth (single retrieval request requested_k=20; cutoffs [1, 5, 10, 20] are prefix slices of that shared ranking, not independent k-specific requests)
- **QA-judged questions:** 0
- **Failed queries / samples:** 0 / 0
- **Duration:** 103.3s

- **Ingestion:** 496 records in 39.27s (12.6 records/s)

## Overall

| Metric | Estimate | 95% CI low | 95% CI high | n |
| --- | --- | --- | --- | --- |
| recall_at_k | 1.0000 | - | - |  |
| precision_at_k | 0.1000 | - | - |  |
| mrr | 0.9500 | 0.8500 | 1.0000 | 10 |
| ndcg_at_k | 0.9631 | 0.8893 | 1.0000 | 10 |
| complete_evidence_coverage_at_k | 1.0000 | - | - |  |
| session_recall_at_k | 1.0000 | - | - |  |
| complete_session_coverage_at_k | 1.0000 | - | - |  |
| document_recall_at_k | 1.0000 | - | - |  |
| turn_recall_at_k | 1.0000 | - | - |  |
| returned_evidence_recall_at_k | 0.2500 | - | - |  |
| complete_returned_evidence_coverage_at_k | 0.2000 | - | - |  |
| returned_evidence_scored_questions | 10.0000 | - | - |  |
| qa_accuracy | - | - | - |  |
| qa_answerable_accuracy | - | - | - |  |
| qa_abstention_accuracy | - | - | - |  |
| qa_mean_score | - | - | - |  |
| qa_unevaluated_questions | 0.0000 | - | - |  |
| retrieval_scored_questions | 10.0000 | - | - |  |
| retrieval_failed_questions | 0.0000 | - | - |  |
| session_scored_questions | 10.0000 | - | - |  |
| total_questions | 10.0000 | - | - |  |
| mean_context_tokens | 951.7000 | - | - |  |
| latency_p50_ms | 6202.0082 | 6057.0200 | 6388.4512 | 10 |
| latency_p95_ms | 6603.0533 | 6333.3900 | 6617.1857 | 10 |
| latency_mean_ms | 6231.1618 | - | - |  |
| latency_count | 10.0000 | - | - |  |
| mean_rerank_pairs | 20.0000 | - | - |  |
| mean_rerank_calls | 1.0000 | - | - |  |
| rerank_skipped_questions | 0.0000 | - | - |  |
| recall_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| hit_at_1 | 0.9000 | - | - |  |
| precision_at_1 | 0.9000 | - | - |  |
| ndcg_at_1 | 0.9000 | - | - |  |
| map_at_1 | 0.9000 | - | - |  |
| complete_evidence_coverage_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| session_recall_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| complete_session_coverage_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| document_recall_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| turn_recall_at_1 | 0.9000 | 0.7000 | 1.0000 | 10 |
| returned_evidence_recall_at_1 | 0.2500 | 0.0000 | 0.4500 | 10 |
| complete_returned_evidence_coverage_at_1 | 0.2000 | 0.0000 | 0.4000 | 10 |
| recall_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| hit_at_5 | 1.0000 | - | - |  |
| precision_at_5 | 0.2000 | - | - |  |
| ndcg_at_5 | 0.9631 | - | - |  |
| map_at_5 | 0.9500 | - | - |  |
| complete_evidence_coverage_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| session_recall_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| complete_session_coverage_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| document_recall_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| turn_recall_at_5 | 1.0000 | 1.0000 | 1.0000 | 10 |
| returned_evidence_recall_at_5 | 0.2500 | 0.0000 | 0.4500 | 10 |
| complete_returned_evidence_coverage_at_5 | 0.2000 | 0.0000 | 0.4000 | 10 |
| recall_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| hit_at_10 | 1.0000 | - | - |  |
| precision_at_10 | 0.1000 | - | - |  |
| ndcg_at_10 | 0.9631 | - | - |  |
| map_at_10 | 0.9500 | - | - |  |
| complete_evidence_coverage_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| session_recall_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| complete_session_coverage_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| document_recall_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| turn_recall_at_10 | 1.0000 | 1.0000 | 1.0000 | 10 |
| returned_evidence_recall_at_10 | 0.2500 | 0.0000 | 0.4500 | 10 |
| complete_returned_evidence_coverage_at_10 | 0.2000 | 0.0000 | 0.4000 | 10 |
| recall_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| hit_at_20 | 1.0000 | - | - |  |
| precision_at_20 | 0.0500 | - | - |  |
| ndcg_at_20 | 0.9631 | - | - |  |
| map_at_20 | 0.9500 | - | - |  |
| complete_evidence_coverage_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| session_recall_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| complete_session_coverage_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| document_recall_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| turn_recall_at_20 | 1.0000 | 1.0000 | 1.0000 | 10 |
| returned_evidence_recall_at_20 | 0.2500 | 0.0000 | 0.4500 | 10 |
| complete_returned_evidence_coverage_at_20 | 0.2000 | 0.0000 | 0.4000 | 10 |
| metric_scored_questions | 10.0000 | - | - |  |
| qa_task_averaged_accuracy | - | - | - |  |
| qa_task_averaged_score | - | - | - |  |
| failed_samples | 0.0000 | - | - |  |
| failed_queries | 0.0000 | - | - |  |

## Retrieval by cutoff (evidence-turn coverage)

| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| 5 | 1.000 | 1.000 | 0.963 | 0.950 | 1.000 | 1.000 | 1.000 |
| 10 | 1.000 | 1.000 | 0.963 | 0.950 | 1.000 | 1.000 | 1.000 |
| 20 | 1.000 | 1.000 | 0.963 | 0.950 | 1.000 | 1.000 | 1.000 |

## Separate evidence accounting

| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |
| --- | --- | --- | --- | --- |
| 1 | 0.900 | 0.900 | 0.250 | 0.200 |
| 5 | 1.000 | 1.000 | 0.250 | 0.200 |
| 10 | 1.000 | 1.000 | 0.250 | 0.200 |
| 20 | 1.000 | 1.000 | 0.250 | 0.200 |

## Evidence coverage under answer token budgets

| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 503.9 | 7.1 | 1.000 | 1.000 | 0.250 | 0.200 |
| 1024 | 1011.0 | 11.4 | 1.000 | 1.000 | 0.250 | 0.200 |
| 2048 | 1837.6 | 19.2 | 1.000 | 1.000 | 0.250 | 0.200 |
| 4096 | 1976.7 | 20.0 | 1.000 | 1.000 | 0.250 | 0.200 |
| 8192 | 1976.7 | 20.0 | 1.000 | 1.000 | 0.250 | 0.200 |

## By category

| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | Complete evidence@k | Complete session@k | QA acc | QA score | Context tokens | P50/P95 ms | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single-session-user | 0.900 | 1.000 | 1.000 | 1.000 | 0.950 | 0.963 | 1.000 | 1.000 | - | - | 951.7 | 6202.0/6603.1 | 10 |