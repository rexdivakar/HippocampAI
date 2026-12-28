# Phase 85: Testing, Coverage and Certification Evidence

Status: **PARTIAL / UNMET** (final coverage and clean-commit certification are re-measured
in Phase 86). Nothing here weakens acceptance criteria: overall meaningful coverage >= 85%
remains required and remains **UNMET**.

## Coverage evidence

Latest trusted-main coverage artifact (`CI` run `52365456838` on commit `afdbc69`,
`python-coverage` artifact):

| Scope | Covered / Total | Coverage | Target | Status |
| --- | ---: | ---: | ---: | --- |
| Overall measurable statements | 30,658 / 48,489 | **63.23%** | >= 85% | **UNMET** |
| `src/hippocampai/core` | 168 / 173 | **97.11%** | >= 90% | **PASS** |
| Non-SAAS all `src/hippocampai` | 30,512 / 48,144 | **63.38%** | — | informational |

Coverage progress from PR #121-PR #123 is measured, not extrapolated: `main` at `6bb43b4`
was 63.14% overall and 63.23% at `afdbc69`; Phase 81 Sonar-closure tests and Phase 82-84
failure-injection/retrieval/device tests add targeted coverage of critical backup,
PostgreSQL-helper, client export/forget, retrieval-excerpt and configuration paths.
Reaching 85% overall requires broader coverage of large legacy/optional modules
(`client.py`, `services/memory_service.py`, `consistency/postgres_store.py`, pipeline
analytics and async API routes); it is not claimed as done.

### Critical-path tests executed

- Backup/restore failure injection between every stage, repeated rollback/resume,
  derived span purge/rebuild and no stale-memory resurrection: Phase 82 suite (18 tests).
- Sonar new-code closure: SQLite/PostgreSQL watermark validation and fallback branches,
  client export/forget artifact cleanup, retrieval device/config parity, telemetry
  exporter parsing: `tests/test_phase81_sonar_quality.py` (29 tests).
- Retrieval quality/evidence selection: `tests/test_phase83_retrieval_quality.py` (6 tests)
  and existing retrieval/hierarchy/span/excerpt suites (70 tests).
- Performance/device/pruning: `tests/test_phase84_performance.py` (6 tests) and existing
  reranker/profile/subquery/pruning suites (44 tests).
- CI/security gates: Phase 81 tests verify nightly workflow enforces all required gates,
  required branch-protection job names, candidate pruning constructor parity and
  quality-gate definitions.

## Actual Qdrant + HTTP API load test

Executed locally on an isolated API/Qdrant stack (artifact
`docs/benchmarks/phase85/loadtest_api_qdrant.json`):

- Seeded 100 memories via `POST /v1/memories/batch` into local Qdrant 1.20.4.
- Ran 8 concurrent HTTP workers x 25 authenticated-disabled recall requests
  `POST /v1/memories:recall` (k=5) against real uvicorn API + Qdrant + Redis.
- Result: **200/200 HTTP 200 responses, 0 errors**, 66.8 req/s, P50 **108.0 ms**,
  P95 **150.5 ms**, P99 **181.7 ms** in 2.99 s wall time.
- This is a real local loadtest, not a production SLA or distributed capacity claim.

Existing Qdrant-backed benchmark runs (full LongMemEval 500 queries, full LoCoMo 1,986
queries, full Qdrant storage) are recorded in Phase 83/84 reports and Phase 86
recertification.

## Scale tiers and BLOCKED capabilities

| Capability / tier | Status | Evidence / reason |
| --- | --- | --- |
| 1K / 10K / 100K synthetic keyword scale | MEASURED (previous Phase 68 artifact) | `docs/benchmarks/phase62-70-certification/scale/phase68_profile.json`: 100K p50/p95 22.50/26.10 ms, cached QPS 43.9, peak RSS 708.6 MB; in-memory Qdrant stub, not a vector/reranker SLA. |
| 1M / 10M tiers | **BLOCKED** | Local host/capacity cannot execute dedicated Qdrant/vector/reranker runs; artifact records reproduction requirements, no intercalated values. |
| k6 / Locust external load generators | **BLOCKED** | `k6` and `locust` packages/binaries are not installed; the HTTP load test above uses Python concurrent clients instead and is recorded as a local substitute. |
| Official QA answer/judge accuracy (LongMemEval, LoCoMo, MemoryAgentBench) | **BLOCKED** | No answer/judge LLM credentials or local runtime; retrieval-only metrics are not answer accuracy. |
| LongMemEval-M dataset | **BLOCKED** | Dataset not available locally. |
| Competitor engines (Mem0, Zep, Graphiti, LangGraph, Letta, Cognee, MemOS, Supermemory) | **BLOCKED / NOT AVAILABLE** | No installed competitor packages/credentials/services; `bench/benchmark_manifest.json` records blocked comparisons honestly. |
| Docker / local Trivy / live OTLP collector | **BLOCKED locally** | Not installed locally; CI Security run `52361369547` completed successfully for Gitleaks/pip-audit/Trivy Python scans. |

## Honest gaps

- Overall coverage <= 63.5% vs >= 85% target: **UNMET** (largest uncovered modules remain
  optional/legacy surfaces and broad service/API request handlers).
- 1M/10M real-infrastructure tiers and competitor end-to-end QA stay **BLOCKED**; no
  pass claim is made.
