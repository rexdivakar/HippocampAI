# Phase 85: Testing, Coverage and Certification Evidence

Status: **PARTIAL / UNMET** (final coverage and clean-commit certification are re-measured
in Phase 86). Nothing here weakens acceptance criteria: overall meaningful coverage >= 85%
remains required and remains **UNMET**.

## Coverage evidence

Latest trusted-main coverage artifacts (`CI` run `52382126293` on commit `17c6f28`,
`python-coverage` unit artifact and `integration-coverage` real PostgreSQL/Qdrant
integration artifact):

| Scope | Covered / Total | Coverage | Target | Status |
| --- | ---: | ---: | ---: | --- |
| Unit job overall statements | 31,766 / 48,528 | **65.46%** | >= 85% | **UNMET** |
| Unit + integration combined overall | 32,769 / 48,528 | **67.53%** | >= 85% | **UNMET** |
| Sonar new-code lines (both artifacts merged) | 18,667 / 23,016 | **81.10%** | >= 80% | **PASS** |
| `src/hippocampai/core` | 168 / 173 | **97.11%** | >= 90% | **PASS** |
| Non-SAAS all `src/hippocampai` | 31,620 / 48,183 | **65.62%** | — | informational |

Coverage progress is measured from CI artifacts, not extrapolated: `main` at `6bb43b4` was
63.14% overall, `afdbc69` was 63.23%, `9c5edce` was 63.82%, and `17c6f28` is **65.46%**
unit-job overall and **67.53%** when the real integration coverage is merged. Phase 81
Sonar-closure tests, Phase 82-84 failure-injection/retrieval/device tests, and the 16
critical-path tests in `tests/test_phase81_sonar_coverage.py` (startup/shutdown, metadata
backup/migration/rollback, SQLite/PostgreSQL queues, mutation batches/leases/scrubbing,
span-index outbox/leases, lexical checkpoints, API audit/ownership helpers, Groq
streaming/circuit behavior, forgetting/export scrubbing) raise both overall and new-code
coverage. Reaching the unchanged 85% overall target still requires broader coverage of
large legacy/optional modules (`client.py`, `services/memory_service.py`,
`consistency/postgres_store.py`, pipeline analytics and async API routes); it is not claimed
as done.

### Critical-path tests executed

- Backup/restore failure injection between every stage, repeated rollback/resume,
  derived span purge/rebuild and no stale-memory resurrection: Phase 82 suite (18 tests).
- Sonar new-code closure: SQLite/PostgreSQL watermark validation and fallback branches,
  client export/forget artifact cleanup, retrieval device/config parity, telemetry
  exporter parsing: `tests/test_phase81_sonar_quality.py` (29 tests); plus
  `tests/test_phase81_sonar_coverage.py` (16 tests) covering API lifespan startup/shutdown,
  PostgreSQL metadata backup/restore/rollback and portable migration safety, SQLite and
  PostgreSQL job queues, mutation-store batches/leases/content scrubbing, span-index
  rebuilds/outbox/leases, lexical-store checkpoints/FTS fallbacks, API error/ownership/audit
  helpers, Groq streaming/circuit behavior and forgetting/export scrubbing.
- Retrieval quality/evidence selection: `tests/test_phase83_retrieval_quality.py` (6 tests)
  and existing retrieval/hierarchy/span/excerpt suites (70 tests).
- Performance/device/pruning: `tests/test_phase84_performance.py` (8 tests) and existing
  reranker/profile/subquery/pruning suites (44 tests).
- CI/security gates: Phase 81 tests verify nightly workflow enforces all required gates,
  required branch-protection job names, candidate pruning constructor parity,
  unit+integration coverage publication/merge and quality-gate definitions.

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

- Local integration suite with coverage: **66 passed, 4 skipped** (PostgreSQL/Docker/
  external-service-only cases documented as skipped; no failures), 2m11s locally and
  5m23s on GitHub Actions CI.
- Security/CI/Sonar closure: PR #124 eliminated all 9 Sonar new-code violations (0 open
  issues); PR #127 merges real integration coverage into the Sonar scan and makes
  diagnostic API failures non-fatal so gate conditions/issues are never masked. Required
  branch-protection checks passed on all merged PRs without `--admin` bypass.

- Unit 65.46% / combined unit+integration 67.53% overall vs >= 85% target: **UNMET**
  (largest uncovered modules remain optional/legacy surfaces and broad service/API
  request handlers). The new-code quality gate >= 80% is met: SonarQube Scan run
  `52383595234` on `main` commit `17c6f28` completed **success** with the merged
  unit+integration report (81.10% new-code line coverage, 0 open new-code issues).
- 1M/10M real-infrastructure tiers and competitor end-to-end QA stay **BLOCKED**; no
  pass claim is made.
