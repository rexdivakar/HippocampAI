# ADR 0004: Retrieval quality, token-efficient context and ingestion throughput

Status: Accepted (implemented on the Phase 31 branch)
Date: 2026-12-27
Context: P1 retrieval/performance gaps measured on actual LongMemEval-S and
LoCoMo runs, plus a regression introduced by Phase 28's tail-preservation change
and the need to preserve correctness while improving quality and ingest speed.

## Decisions

1. **Preserved rerank tails are backfill-only.** When a bounded cross-encoder
   reranks a subset, candidates outside the reranked subset retain their fused
   order but are ranked in a lower tier than every model-reranked candidate and
   receive no synthetic neutral rerank contribution. This fixes the Phase 28
   regression where tail candidates received `(0 + 10) / 20 = 0.5` rerank
   normalization and displaced reranked results on LongMemEval.
2. **Soft session diversification only applies to explicit multi-session
   comparison queries.** Turn-level memories from one conversation are distinct
   evidence turns, not duplicate chunks; the previous default cap of one result
   per session discarded answer turns on LoCoMo. Duplicate-text collapse still
   removes exact duplicate chunks for every query, and explicit
   `RETRIEVAL_MAX_PER_SESSION` overrides remain strict.
3. **Dual lexical postings (exact + Porter-stemmed).** `PersistentLexicalStore`
   maintains `lexical_fts` (`unicode61`) and `lexical_fts_stem`
   (`porter unicode61`) over the same durable `lexical_docs`, rank-fusing both
   postings. Existing databases self-heal by creating the stem index and
   backfilling from `lexical_docs` without touching sync checkpoints. The
   in-memory FTS5 fallback uses the same Porter tokenizer.
4. **Query-aware rerank windows and bounded excerpts.** Long memories are
   truncated for reranking and returned context by selecting the overlapping
   window with the highest query-term coverage instead of always keeping the
   leading characters. `RETRIEVAL_EXCERPT_MAX_CHARS` (default 1,800) bounds
   returned text while preserving memory IDs and recording `excerpted` +
   `original_text_chars` in breakdown; full payloads remain in storage. The
   evaluation harness counts context tokens with the engine tokenizer when
   available and records the tokenizer method.
5. **Hierarchical session-neighborhood boost.** Adjacent turns in a session
   provide question context around an answer turn. Top results propagate a
   bounded score bonus (radius 2, decay 0.9) to adjacent candidates already in
   the hydrated candidate pool; the bonus is recorded in breakdown and does not
   cross tenants/sessions or visibility filters.
6. **Reranker-primary default scoring.** Production Config defaults weight
   cross-encoder rerank signal above fused similarity when reranking is active,
   and disable the synthetic-calibration skip by default (exact/calibrated
   gating remains opt-in and direct retriever defaults remain compatible).
   Graph/feedback weight fields and their defaults are preserved.
7. **Ingestion throughput without weakening durability.** Batch ingestion
   (128 default) pre-trims documents to the effective model window before
   tokenization, extracts graph entities/facts from a bounded 1,000-char prefix
   (configurable), caps categorization scanning, optimizes linear identifier
   extraction, caches repeated tenant Qdrant filters, and uses one sequential
   search worker by default (measured faster than GIL/HTTP contention). All
   mutation coordination, durability, provenance, deletion and isolation paths
   remain intact.

## Consequences

- LongMemEval recall ordering and LoCoMo turn-level recall improved materially;
  reranking tail preservation no longer causes quality regressions.
- Context token counts drop via focused excerpts; callers needing full raw text
  should fetch by memory ID or disable `RETRIEVAL_EXCERPT_MAX_CHARS`.
- Porter postings double FTS storage modestly in exchange for better
  morphological recall while exact postings preserve precision.
- Latency remains above strict stretch targets on CPU; measured gaps are
  documented rather than hidden.
