# Performance Tuning Guide

This guide covers configuration and operational levers for retrieval latency,
ingestion throughput, memory usage and caching in HippocampAI. Measured
full-dataset and load-tier evidence, including every unmet target and
limitation, is published in [Benchmarks](benchmarks.md); historical performance
profiling reports are preserved in the [engineering history archive](ENGINEERING_HISTORY.md).

## Retrieval latency levers

- **Reranking budget:** `TOP_K_FINAL`, `RERANK_MAX_CANDIDATES`,
  `RERANK_BALANCED_MAX_CANDIDATES`, `RERANK_BATCH_SIZE`, `RERANK_DEADLINE_MS`
  and `RERANK_MAX_PAIR_TOKENS` control candidate depth, batching and pair-token
  limits. Lower candidate counts reduce tail latency but can reduce recall or
  complete-evidence quality.
- **Opt-in fast reranker ceiling:** `RERANK_FAST_MAX_LENGTH` is unset by default
  (legacy tokenizer maximum). A ceiling of 64 was measured on LongMemEval and
  regressed required quality gates, so it remains opt-in only and is not
  recommended as a default.
- **Search concurrency/depth:** `TOP_K_QDRANT`, `RETRIEVAL_SEARCH_WORKERS`,
  `MULTI_HOP_MAX_SUBQUERIES` and `RETRIEVAL_PROFILE` (`balanced` default vs
  `deep`) trade candidate breadth/latency; deeper profiles can roughly double
  tail latency without closing quality gaps in measured ablations.
- **Embedding device/model:** `EMBED_DEVICE=mps` (Apple) or CPU changes local
  embedding latency; changing embedding model requires semantic/revision
  compatibility and migration controls (`EMBED_MODEL`, migration routes).
- **Query cache:** local cache (`CACHE_BACKEND=local`) or Redis
  (`CACHE_BACKEND=redis` with `REDIS_URL`) caches query results with
  content-version and generation validation; warm repeated queries are much
  faster than cold unique queries.

## Ingestion throughput levers

- Use batch ingestion (`add_memories` / batch REST routes) with
  `EMBED_BATCH_SIZE` (default 32; benchmark runs used 128), and keep
  `ENABLE_SPAN_VECTORS=false` unless span retrieval is explicitly needed — span
  indexing adds substantial ingestion cost.
- Keep `LLM_PROVIDER=none` for deterministic retrieval/extraction-free ingest;
  hosted/local LLM extraction adds provider latency and cost.
- `AUTO_DEDUP_ENABLED`, `AUTO_CONSOLIDATION_ENABLED` and background tasks add
  maintenance work; tune intervals or disable where deterministic ingestion is
  prioritized.
- Durable mutation/outbox and backup barriers remain active for consistency;
  do not disable them by bypassing supported APIs.

## Memory and storage

- Local SQLite metadata/lexical/jobs are single-node and single-writer; use
  PostgreSQL + Redis + Celery/RQ (`DEPLOYMENT_PROFILE=distributed`) for
  multi-worker shared deployments.
- Qdrant payload indexes and collection schema are managed safely; payload
  filters (user/tenant/type/session) should match query patterns.
- Cache limits (`LOCAL_CACHE_MAX_ENTRIES`, `LOCAL_CACHE_MAX_BYTES`) bound
  process memory; Redis memory policy is configured by the operator.
- Context assembly uses `CONTEXT_TOKEN_BUDGET`/hard formatted-output limits and
  bounded retrieval excerpts (`RETRIEVAL_EXCERPT_MAX_CHARS`) to keep prompts
  within model limits.

## Load testing and capacity

- Reproducible local load tiers use `bench/loadtest/` scripts (k6 cold/warm
  recall, Locust mixed/read scenarios) against isolated disposable SQLite/Qdrant
  state; results and caveats are in [docs/benchmarks/load-scale/](benchmarks/load-scale/README.md).
- Local single-host measurements are not production SLAs; 1M/10M infrastructure
  tiers are unavailable locally and must be validated on dedicated deployments.
- Monitor Prometheus/OTLP metrics (retrieval latency, cache hit/miss, queue jobs,
  consistency pending operations, provider errors) alongside server CPU/RSS and
  Qdrant index lag; see [Monitoring and observability](MONITORING_INTEGRATION_GUIDE.md).

## Known measured gaps (current publication)

- LongMemEval-S engineering targets for Recall@5, complete session coverage@5,
  P95 latency and ingestion remain unmet; LongMemEval performance latency and
  ingestion targets fail.
- LoCoMo retrieval-quality targets (Recall@5, multi-hop Recall@5, complete
  evidence and session coverage) remain unmet; P95 latency and ingestion pass
  in the primary run.
- Official QA accuracy and 1M/10M tiers remain blocked; no performance claim
  substitutes for those measurements. See [Benchmarks](benchmarks.md) for exact
  values and gate outcomes.
