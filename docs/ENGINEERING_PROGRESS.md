# HippocampAI engineering progress tracker

This file is the persistent resume point for multi-session modernization work.
Update it after each completed phase, PR, or blocker. Never mark work verified
without running the referenced tests/checks.

- **Baseline:** `main` at `39e6ef8` (PRs #48–#63 and #39 merged; no open PRs or issues at start).
- **Current phase:** Phase 1 — security and correctness hardening.
- **Last updated:** 2026-12-25

## Phase status

| Phase | Scope | Status | Evidence / notes |
|-------|-------|--------|------------------|
| 0 | PR reconciliation and main stabilization | COMPLETE | PRs #54, #57–#63 and #39 reconciled/merged (#39 conflicts resolved to torch 2.16.0 lock upgrade; PR #61 lint fixed; #59 healthcheck escape fixed; #60 lock ambiguity fixed). |
| 1 | Security, tenant isolation, data consistency, correctness | IN PROGRESS | Auth middleware / secondary-route tenant binding / admin / session / Socket.IO hardening implemented on `feat/phase1-security-correctness` with regression tests. |
| 2 | Baselines, profiling, dependency audit | PENDING | Needs Qdrant API key for full remote integration/benchmark runs; Redis DB15 reachable. |
| 3 | Storage/runtime dependency isolation (SQLite, local cache, durable jobs) | PENDING | Uses ADR Option A: Qdrant authoritative for memory records; SQLite for auth/accounts/jobs/audit/tenant metadata; PostgreSQL/Redis/Celery optional distributed extensions. |
| 4 | Deployment profiles, packaging, migration/rollback | PENDING | Embedded / standalone / distributed profiles. |
| 5 | Selective retention, truth maintenance, adaptive retrieval, graph | PENDING | |
| 6 | Context assembly, consolidation/forgetting, feedback ranking | PENDING | |
| 7 | Providers, MCP, SDK/REST consistency | PENDING | |
| 8 | Performance, frontend, operational diagnostics | PENDING | |
| 9 | Comprehensive tests/benchmarks, docs, release readiness | PENDING | |

## Task ledger

| Phase | Task | Priority | Status | Evidence | Files | Test results | Commit | PR | Blockers |
|-------|------|----------|--------|----------|-------|--------------|--------|----|----------|
| 0 | Reconcile conflicted PR #54 | High | DONE | Merged `c845ea3` after import conflict resolution; targeted suite 70 passed locally; CI merged | `src/hippocampai/api/async_app.py` | 70 passed locally; CI merged | `c845ea3` | #54 | — |
| 0 | Reconcile conflicted PR #39 | Medium | DONE | Merged `718c330`; retained torch 2.16.0 lock update; `uv lock --check` passed | `uv.lock`, `pyproject.toml` | locked dry-run passed; CI merged | `718c330` | #39 | — |
| 1 | Fail-closed auth middleware, global tenant binding, real admin checks, session/ID-route ownership, Socket.IO API-key auth, legacy `get_current_user` binding | High | PR OPEN | Code changes + `tests/test_security_phase1.py` (17 tests) + existing tenant tests | `api/middleware.py`, `api/deps.py`, `api/session_routes.py`, `api/prospective_routes.py`, `api/trigger_routes.py`, `api/feedback_routes.py`, `api/procedural_routes.py`, `api/migration_routes.py`, `api/websocket.py`, `api/async_app.py`, `procedural/procedural_memory.py`, `frontend/src/hooks/useWebSocket.ts`, `tests/test_security_phase1.py` | Targeted: 21 passed (security + tenant scope); 96 passed in broader selected set; frontend `npm run build` passed; Redis DB15 round-trip passed; full suite blocked on Qdrant 401 | `962c428` | [#64](https://github.com/rexdivakar/HippocampAI/pull/64) | Remote Qdrant requires API key (user-provided endpoint returns 401 on `/collections`); full unit/integration suite and benchmarks pending key |
| 1 | Cleanup: remove redundant files; track verified unused/duplicate modules | Medium | PENDING | Initial static scan found candidates (`monitoring/memory_health.py` vs `pipeline/memory_health.py`, unused API router mounts) — not yet verified/removed | — | — | — | — | Do not delete without contract/test verification |
| 2 | Establish performance/quality baseline with provided Redis/Qdrant | High | PENDING | Redis DB15 ping verified; Qdrant healthz verified but collections require key | — | — | — | — | Qdrant API key; SonarQube gate details/token if available |

## Research baseline and priorities (from user research session)

- **Competitive baselines:** synthetic/harness comparisons run against Mem0 OSS and LangGraph (LangGraph used a nonpersistent in-memory store; latency comparisons are approximate due to different CPU hosts). Zep/Graphiti, Letta, and additional memory frameworks are planned targets, not yet benchmarked.
- **Measured historical baseline before retention fixes:** Evidence Recall@5 33.3% (HippocampAI) vs 77.1% (Mem0/LangGraph); MRR@5 0.239 vs 0.638; P50 61.37 ms vs 13.46/13.63 ms; P95 68.79 ms vs 17.82/15.26 ms; ingestion 17.34/s vs 68.37/89.73/s on the 48-question smoke workload. These are historical measurements, not current claims.
- **Post-fix smoke baseline reported in the session:** 91.7% evidence recall@5 on the same 48-question workload (Mem0/LangGraph 77.1%), still slower; Rust RRF parity passed but did not beat Python heap at 1k/10k candidates, so native acceleration remains experimental and only eligible with measured end-to-end evidence.
- **Priority order:** correctness and retention first; retrieval intelligence (routing, hybrid fusion, reranking, temporal/multi-hop); temporal truth maintenance and lifecycle; lean infrastructure (Qdrant + SQLite/optional PG/Redis/Celery) and model-agnostic provider contracts; reproducible competitive benchmarks and public reports only from verified commits.
- **Benchmark/eval expansion:** LoCoMo, LongMemEval/V2, synthetic retention, contradiction, multi-hop, tenant isolation, concurrency, and 1k/10k/100k/1M scale tiers. Report Recall@5, Hit@5, MRR, nDCG, P50/P95/P99, throughput, storage amplification and operation counts with provenance.
- **Differentiators to build:** higher retrieval quality with fewer LLM calls, verified retention without accidental loss, time-aware explainable memory, low-cost self-hosted operation, transparent reproducible metrics.
- **Ethics/accuracy guardrails:** do not present targets as achieved; do not claim superiority without matched, reproducible runs; distinguish mocked contract tests from live integrations; avoid adding Rust/compiled components without measured benefit.

## Environment / resources

- Remote Qdrant: `http://100.86.120.52:6333` — `/healthz` and `/readyz` OK, but `/collections` returns **401 Must provide an API key**.
- Remote Redis: `100.86.120.52:6379` DB 15 reachable with provided password (`PING`/`DBSIZE` OK); avoid touching other DBs.
- Local Docker/SQLite CLI not required for unit tests; no local Qdrant server. Use disposable namespaces and never modify production data.
- Auth/DB tests use fakes/local SQLite where possible; real PostgreSQL/Celery integration requires a disposable environment.

## Next actionable tasks

1. Obtain Qdrant API key (or approve a disposable local Qdrant binary) to run the complete unit/integration suite against the provided services.
2. Commit/push/open the Phase 1 security PR and address CI/review findings.
3. Verify and remove redundant code on an isolated cleanup branch with regression tests (start with duplicate memory-health implementations after checking imports/exports/public contracts).
4. Phase 2 baseline profiling and dependency audit.
