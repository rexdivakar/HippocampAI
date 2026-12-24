<!-- HIPPOCAMPAI_COMPARISON_PUBLISHER -->
# HippocampAI memory retrieval comparison

Profile: **research** | Generated: 2026-12-24T21:26:13.318203+00:00 | Commit: `8b72f1f19880ddb3ea8ccace73f8a3b6f402eb1d`
[GitHub Actions run 51665143544](https://github.com/rexdivakar/HippocampAI/actions/runs/51665143544)

![Evidence recall and latency comparison](comparison.svg)

All systems receive identical text and questions, use the same local BGE embedding checkpoint, and return at most five records. HippocampAI and Mem0 use ephemeral Qdrant servers; LangGraph uses its nonpersistent InMemoryStore. No answer-generation LLM is used. Mem0 runs with inference disabled; HippocampAI uses its native retrieval pipeline. Timings are single-run API timings after warmup, on separate GitHub-hosted CPU runners; CPU differences and implementation-specific indexing/reranking affect latency.

The LoCoMo and LongMemEval-S rows are fixed **evidence-retrieval subsets**, not official end-to-end question-answering leaderboard scores. Unmapped/ambiguous result text consumes a retrieval slot but does not earn credit. All three backends passed positive and negative user-isolation controls.

## synthetic

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 288 | 96 | 83.3% | 83.3% | 0.694 | 334.74 | 372.26 | 10.28 | 0/480 |
| Mem0 OSS | 288 | 96 | 76.0% | 76.0% | 0.614 | 13.40 | 21.57 | 77.36 | 0/480 |
| LangGraph InMemoryStore | 288 | 96 | 76.0% | 76.0% | 0.614 | 13.11 | 13.69 | 105.19 | 0/480 |

## longmemeval

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 4125 | 6 | 100.0% | 83.3% | 1.000 | 5647.55 | 6547.07 | 3.26 | 0/30 |
| Mem0 OSS | 4125 | 6 | 83.3% | 75.0% | 0.833 | 17.22 | 22.16 | 23.89 | 0/30 |
| LangGraph InMemoryStore | 4125 | 6 | 83.3% | 75.0% | 0.833 | 23.01 | 25.23 | 27.79 | 0/30 |

## Environment

- **HippocampAI 0.6.1** — AMD EPYC 7763 64-Core Processor; Python 3.11.18; sentence-transformers 2.7.0.
- **Mem0 OSS 2.2.1** — Intel(R) Xeon(R) 6975P-C; Python 3.11.18; sentence-transformers 2.7.0.
- **LangGraph InMemoryStore 4.4.2** — Intel(R) Xeon(R) 6975P-C; Python 3.11.18; sentence-transformers 2.7.0.

Embedding: `BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.

Dataset SHA-256 hashes:

Sources: [LongMemEval (Wu et al.)](https://github.com/xiaowu0162/LongMemEval) and [LoCoMo (Maharana et al.)](https://github.com/snap-research/locomo). LoCoMo is CC BY-NC 4.0 and is opt-in for non-commercial research only.

- longmemeval: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`

[Machine-readable results](comparison.json)

## Recall by question category

![Category-level evidence recall](comparison-quality.svg)

| Dataset | Category | Backend | Questions | Recall@5 |
|---|---|---|---:|---:|
| longmemeval | knowledge-update | HippocampAI | 1 | 100.0% |
| longmemeval | knowledge-update | Mem0 OSS | 1 | 100.0% |
| longmemeval | knowledge-update | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | multi-session | HippocampAI | 1 | 50.0% |
| longmemeval | multi-session | Mem0 OSS | 1 | 50.0% |
| longmemeval | multi-session | LangGraph InMemoryStore | 1 | 50.0% |
| longmemeval | single-session-assistant | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-assistant | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-assistant | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | single-session-preference | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-preference | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-preference | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | single-session-user | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-user | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-user | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | temporal-reasoning | HippocampAI | 1 | 50.0% |
| longmemeval | temporal-reasoning | Mem0 OSS | 1 | 0.0% |
| longmemeval | temporal-reasoning | LangGraph InMemoryStore | 1 | 0.0% |
| synthetic | fact | HippocampAI | 44 | 100.0% |
| synthetic | fact | Mem0 OSS | 44 | 100.0% |
| synthetic | fact | LangGraph InMemoryStore | 44 | 100.0% |
| synthetic | preference | HippocampAI | 52 | 69.2% |
| synthetic | preference | Mem0 OSS | 52 | 55.8% |
| synthetic | preference | LangGraph InMemoryStore | 52 | 55.8% |
