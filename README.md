<!-- HIPPOCAMPAI_COMPARISON_PUBLISHER -->
# HippocampAI memory retrieval comparison

Profile: **research** | Generated: 2026-12-26T16:31:30.868495+00:00 | Commit: `a3761be668f5c215c884b45d689f4da126024b97`
[GitHub Actions run 51974313122](https://github.com/rexdivakar/HippocampAI/actions/runs/51974313122)

![Evidence recall and latency comparison](comparison.svg)

All systems receive identical text and questions, use the same local BGE embedding checkpoint, and return at most five records. HippocampAI and Mem0 use ephemeral Qdrant servers; LangGraph uses its nonpersistent InMemoryStore; Zep/Graphiti OSS uses Neo4j in deterministic no-LLM extraction mode with episode BM25 retrieval. Zep Cloud appears when the repository `ZEP_API_KEY` secret is configured. No answer-generation LLM is used in the default published comparison; Mem0 runs with inference disabled and HippocampAI uses its native retrieval pipeline. Timings are single-run API timings after warmup, on separate GitHub-hosted CPU runners; CPU differences and implementation-specific indexing/reranking affect latency.

The LoCoMo and LongMemEval-S rows are fixed **evidence-retrieval subsets**, not official end-to-end question-answering leaderboard scores. Unmapped/ambiguous result text consumes a retrieval slot but does not earn credit. Every measured backend passed identical positive and negative user-isolation controls.

## synthetic

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 288 | 96 | 86.5% | 86.5% | 0.775 | 391.67 | 633.93 | 22.37 | 0/480 |
| Mem0 OSS | 288 | 96 | 76.0% | 76.0% | 0.614 | 19.69 | 25.77 | 35.11 | 0/480 |
| LangGraph InMemoryStore | 288 | 96 | 76.0% | 76.0% | 0.614 | 16.73 | 17.83 | 79.24 | 0/480 |
| Zep/Graphiti OSS (Neo4j) | 288 | 96 | 100.0% | 100.0% | 0.694 | 12.04 | 22.19 | 39.78 | 0/480 |

## longmemeval

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 4125 | 6 | 100.0% | 91.7% | 1.000 | 4753.48 | 5763.30 | 9.79 | 0/30 |
| Mem0 OSS | 4125 | 6 | 83.3% | 75.0% | 0.833 | 21.45 | 28.50 | 10.36 | 0/30 |
| LangGraph InMemoryStore | 4125 | 6 | 83.3% | 75.0% | 0.833 | 25.10 | 40.09 | 17.91 | 0/30 |
| Zep/Graphiti OSS (Neo4j) | 4125 | 6 | 100.0% | 91.7% | 0.867 | 44.97 | 162.53 | 63.46 | 0/30 |

Zep Cloud is not shown in this run because the repository `ZEP_API_KEY` secret is not configured; Zep/Graphiti OSS is included above.

## Environment

- **HippocampAI 0.6.1** — AMD EPYC 7763 64-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.
- **Mem0 OSS 2.2.1** — AMD EPYC 9V74 80-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.
- **LangGraph InMemoryStore 4.4.2** — AMD EPYC 9V45 96-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.
- **Zep/Graphiti OSS (Neo4j) 1.0.1** — AMD EPYC 9V74 80-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.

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
| longmemeval | knowledge-update | Zep/Graphiti OSS (Neo4j) | 1 | 100.0% |
| longmemeval | multi-session | HippocampAI | 1 | 50.0% |
| longmemeval | multi-session | Mem0 OSS | 1 | 50.0% |
| longmemeval | multi-session | LangGraph InMemoryStore | 1 | 50.0% |
| longmemeval | multi-session | Zep/Graphiti OSS (Neo4j) | 1 | 50.0% |
| longmemeval | single-session-assistant | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-assistant | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-assistant | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | single-session-assistant | Zep/Graphiti OSS (Neo4j) | 1 | 100.0% |
| longmemeval | single-session-preference | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-preference | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-preference | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | single-session-preference | Zep/Graphiti OSS (Neo4j) | 1 | 100.0% |
| longmemeval | single-session-user | HippocampAI | 1 | 100.0% |
| longmemeval | single-session-user | Mem0 OSS | 1 | 100.0% |
| longmemeval | single-session-user | LangGraph InMemoryStore | 1 | 100.0% |
| longmemeval | single-session-user | Zep/Graphiti OSS (Neo4j) | 1 | 100.0% |
| longmemeval | temporal-reasoning | HippocampAI | 1 | 100.0% |
| longmemeval | temporal-reasoning | Mem0 OSS | 1 | 0.0% |
| longmemeval | temporal-reasoning | LangGraph InMemoryStore | 1 | 0.0% |
| longmemeval | temporal-reasoning | Zep/Graphiti OSS (Neo4j) | 1 | 100.0% |
| synthetic | fact | HippocampAI | 44 | 100.0% |
| synthetic | fact | Mem0 OSS | 44 | 100.0% |
| synthetic | fact | LangGraph InMemoryStore | 44 | 100.0% |
| synthetic | fact | Zep/Graphiti OSS (Neo4j) | 44 | 100.0% |
| synthetic | preference | HippocampAI | 52 | 75.0% |
| synthetic | preference | Mem0 OSS | 52 | 55.8% |
| synthetic | preference | LangGraph InMemoryStore | 52 | 55.8% |
| synthetic | preference | Zep/Graphiti OSS (Neo4j) | 52 | 100.0% |
