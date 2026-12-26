# Phase 16 request correlation and retrieval stage observability (2026-12-26)

Observability slice stacked on Phase 15 (`feat/phase15-provider-circuit-breaker`).

## What changed

### Request correlation IDs

- Added pure ASGI `RequestCorrelationMiddleware` in `api/middleware.py`:
  - Preserves a valid inbound `X-Request-ID` (`[A-Za-z0-9._:-]{1,128}`) or
    generates a UUID for missing/invalid values.
  - Exposes the ID on `request.state.request_id`, structured logging context
    (`request_id_var`) for the request lifetime, and always adds
    `X-Request-ID` to responses (including middleware-generated errors such as
    `401`/`413`).
- Registered outermost on the async app (and on the legacy app alongside auth)
  so correlation applies before body-limit/auth handling.

### Retrieval stage and cache metrics

- Added `hippocampai_retrieval_stage_duration_seconds{stage}` Prometheus
  histogram and instrumented `HybridRetriever` stages: `embedding`,
  `vector_search`, `bm25_search`, `hydrate`, `fusion`, `graph_search`, `rerank`
  and `scoring`. Metric failures are logged at debug and never break retrieval.
- `MemoryManagementService.recall_memories` now records cache hit/miss counters
  (`cache_hits_total`/`cache_misses_total` labels `cache_type="query"`) and
  search duration/counters distinguishing `cache` vs `hybrid` retrieval.

## Local verification

- New tests (`tests/test_phase16_observability.py`): **7 passed** — valid ID
  propagation, UUID generation for missing/invalid/oversized IDs, correlation
  header on `413`, middleware registration on async app, all hybrid retrieval
  stages, vector-only skipping BM25 stage, metric failure swallowing, and
  service recall cache miss/hit metric distinction.
- Targeted suites (`test_retrieval.py`, `test_phase12_security_limits_redaction.py`,
  `test_phase13_service_lifecycle_api.py`): **26 passed** (**33 combined**).
- Local script (`scripts/verify_phase16_local.py`): **6 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1050 passed, 20 skipped, 58 deselected**
  in 566.88s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- OpenTelemetry/Langfuse exporters, per-provider cost/storage dashboards,
  content-free request audit plumbing with request IDs, and frontend memory
  inspection views remain open.
- Retrieval quality optimization beyond instrumentation (FTS5/sparse/hybrid
  routing evaluation, diversity/multi-hop budgets, adaptive top-K) and matched
  benchmark runs remain open, as do provider streaming/fallback, MCP remote
  auth/scopes, unified service/client lifecycle live state, distributed
  Celery/RQ and live PostgreSQL validation, and CI/SBOM/coverage/release gates.
