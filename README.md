<!-- HIPPOCAMPAI_COMPARISON_PUBLISHER -->
# HippocampAI memory retrieval comparison

Profile: **research** | Generated: 2026-12-27T00:04:10.955497+00:00 | Commit: `057266cd8c8e49c1be7fb1c4d26c1f97f09b739b`
[GitHub Actions run 52027899633](https://github.com/rexdivakar/HippocampAI/actions/runs/52027899633)

![Evidence recall and latency comparison](comparison.svg)

All systems receive identical text and questions, use the same local BGE embedding checkpoint, and return at most five records. HippocampAI and Mem0 use ephemeral Qdrant servers; LangGraph uses its nonpersistent InMemoryStore; Zep/Graphiti OSS uses Neo4j in deterministic no-LLM extraction mode with episode BM25 retrieval. Zep Cloud appears when the repository `ZEP_API_KEY` secret is configured. No answer-generation LLM is used in the default published comparison; Mem0 runs with inference disabled and HippocampAI uses its native retrieval pipeline. Timings are single-run API timings after warmup, on separate GitHub-hosted CPU runners; CPU differences and implementation-specific indexing/reranking affect latency.

The LoCoMo and LongMemEval-S rows are fixed **evidence-retrieval subsets**, not official end-to-end question-answering leaderboard scores. Unmapped/ambiguous result text consumes a retrieval slot but does not earn credit. Every measured backend passed identical positive and negative user-isolation controls.

## synthetic

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 288 | 96 | 86.5% | 86.5% | 0.762 | 291.40 | 402.20 | 33.53 | 0/480 |
| Mem0 OSS | 288 | 96 | 76.0% | 76.0% | 0.614 | 11.62 | 18.32 | 86.03 | 0/480 |
| LangGraph InMemoryStore | 288 | 96 | 76.0% | 76.0% | 0.614 | 19.50 | 20.08 | 64.38 | 0/480 |
| Zep/Graphiti OSS (Neo4j) | 288 | 96 | 100.0% | 100.0% | 0.694 | 9.47 | 20.10 | 28.87 | 0/480 |

## longmemeval

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 4125 | 6 | 100.0% | 91.7% | 1.000 | 3395.64 | 4037.65 | 13.59 | 0/30 |
| Mem0 OSS | 4125 | 6 | 83.3% | 75.0% | 0.833 | 16.43 | 17.40 | 23.16 | 0/30 |
| LangGraph InMemoryStore | 4125 | 6 | 83.3% | 75.0% | 0.833 | 30.24 | 36.21 | 16.14 | 0/30 |
| Zep/Graphiti OSS (Neo4j) | 4125 | 6 | 100.0% | 91.7% | 0.867 | 44.52 | 101.10 | 48.10 | 0/30 |

Zep Cloud is not shown in this run because the repository `ZEP_API_KEY` secret is not configured; Zep/Graphiti OSS is included above.

## Environment

- **HippocampAI 0.6.1** — AMD EPYC 9V45 96-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.
- **Mem0 OSS 2.2.1** — Intel(R) Xeon(R) 6975P-C; Python 3.11.18; sentence-transformers 5.7.0.
- **LangGraph InMemoryStore 4.4.2** — AMD EPYC 9V74 80-Core Processor; Python 3.11.18; sentence-transformers 5.7.0.
- **Zep/Graphiti OSS (Neo4j) 1.0.1** — Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz; Python 3.11.18; sentence-transformers 5.7.0.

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
