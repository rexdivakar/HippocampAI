# Architecture Decision Records

ADRs capture architectural decisions, trade-offs and consequences for
HippocampAI. They are technical decision records, not current benchmark or
status claims; current results and blockers live in
[Benchmarks](../benchmarks.md).

- [0001 — Memory engine architecture and backends](0001-memory-engine-architecture-and-backends.md)
- [0002 — Retrieval performance and lexical change tracking](0002-retrieval-performance-and-lexical-change-tracking.md)
- [0003 — Lock indexes, lexical checkpoints and lifecycle canonicalization](0003-lock-indexes-lexical-checkpoints-and-lifecycle-canonicalization.md)
- [0004 — Retrieval quality, token efficiency and ingestion](0004-retrieval-quality-token-efficiency-and-ingestion.md)
- [0005 — Real reranker deadlines and evidence-span accounting](0005-real-reranker-deadlines-and-evidence-span-accounting.md)
- [0006 — Canonical hierarchy metadata and span-first retrieval](0006-canonical-hierarchy-metadata-and-span-first-retrieval.md)
- [0007 — Durable global job checkpoints](0007-durable-global-job-checkpoints.md)
- [0008 — Payload hydration, tenant FTS and rerank budgets](0008-payload-hydration-tenant-fts-and-rerank-budgets.md)
- [0009 — Batched ingestion mutations and empty-tenant dedup](0009-batched-ingestion-mutations-and-empty-tenant-dedup.md)
- [0010 — Correctness invariants, lexical checkpoint CAS and opt-in child-span vectors](0010-correctness-and-retrieval-intelligence.md)
- [0011 — Bounded query parsing, Qdrant child-span ANN index and durable recovery](0011-security-scalable-spans-and-retrieval.md)
- [0012 — Span generations and background sync](0012-span-generations-and-background-sync.md)
