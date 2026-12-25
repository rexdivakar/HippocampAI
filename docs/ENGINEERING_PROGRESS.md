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
| 2 | Baselines, profiling, dependency audit | PENDING | Isolated remote Qdrant/Redis integration verification completed (58 passed). Ready for reproducible benchmark baseline capture and dependency audit. |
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
| 1 | Fail-closed auth middleware, global tenant binding, real admin checks, session/ID-route ownership, Socket.IO API-key auth, legacy `get_current_user` binding | High | PR OPEN | Code changes + `tests/test_security_phase1.py` (17 tests) + existing tenant tests; CI 22 pass/3 skip | `api/middleware.py`, `api/deps.py`, `api/session_routes.py`, `api/prospective_routes.py`, `api/trigger_routes.py`, `api/feedback_routes.py`, `api/procedural_routes.py`, `api/migration_routes.py`, `api/websocket.py`, `api/async_app.py`, `procedural/procedural_memory.py`, `frontend/src/hooks/useWebSocket.ts`, `tests/test_security_phase1.py` | Targeted: 21 passed (security + tenant scope); 96 passed broader selected set; frontend `npm run build` passed; Redis DB15 round-trip passed | `962c428`, `52bc0b8`, `8406c71` | [#64](https://github.com/rexdivakar/HippocampAI/pull/64) | Branch merge blocked by base branch lock (`lock_branch: true`) until user unlocks/merges |
| 1 | Cleanup: remove 3 verified-unused legacy modules; honor `REDIS_URL` in Redis test fixture; ignore local agent skill dirs | Medium | PR OPEN | Verified `client_extensions.py`, `services/consolidation_service.py`, `services/deduplication_service.py` had no references/exports before removal; Sourcery reviewed positively | `src/hippocampai/client_extensions.py` (deleted), `services/consolidation_service.py` (deleted), `services/deduplication_service.py` (deleted), `tests/test_memory_management_api.py`, `.gitignore` | `ruff check .` passed; 164-module import smoke passed; selected 108 tests passed; memory-management API suite 18 tests passed with Redis DB15 fixture | `cd1c4f5`, `7840f65`, `f661b43` | [#65](https://github.com/rexdivakar/HippocampAI/pull/65) | Merge blocked by base branch lock until user unlocks/merges |
| 1 | Context assembly: implement `entity_focus` ranking, enforce `max_items` before summarization, add `DropReason.MAX_ITEMS`, preserve summarized relevance | High | PR OPEN | Bounded ≤0.2 focus bonus; non-matching memories remain eligible; docs updated | `context/assembler.py`, `context/models.py`, `docs/context_assembly.md`, `tests/test_context_entity_focus.py` | `ruff` passed; context tests 11 passed; full feature-branch unit suite 857 passed / 20 skipped against local Qdrant + provided Redis DB15 (after fixture fix on PR #65, temporary patch reverted) | `35af6dd` | [#66](https://github.com/rexdivakar/HippocampAI/pull/66) | Merge blocked by base branch lock until user unlocks/merges |
| 1 | Reliability: retry transient Qdrant HTTP 429/5xx responses, not deterministic 4xx | Medium | PR OPEN | Retry predicate classifies connection/timeout/OS errors, 429/5xx and retry-after wrappers as transient; 400/401/404 not retried | `src/hippocampai/utils/retry.py`, `tests/test_qdrant_retry.py` | `ruff check`/format passed; 4 retry tests passed | `178b216` | [#67](https://github.com/rexdivakar/HippocampAI/pull/67) | Merge blocked by base branch lock until user unlocks/merges |
| 1 | Integrated validation of PRs #64–#67 (merged in disposable worktree) | High | DONE | All four branches merged cleanly; ran against local disposable Qdrant 1.20.4 + provided Redis DB15, namespace `local-integration-20261225`; remote verification used unique namespace `phase1int-20261225`, env collection overrides, provided Qdrant/Redis DB15 | — | Unit suite (not integration/benchmark): 885 passed, 20 skipped, 58 deselected. Remote integration suite: 58 passed, 905 deselected. Cleanup confirmed remote Qdrant 0 collections, Redis DB15/DB14 empty, DB0 3 pre-existing keys untouched | — | [#64](https://github.com/rexdivakar/HippocampAI/pull/64), [#65](https://github.com/rexdivakar/HippocampAI/pull/65), [#66](https://github.com/rexdivakar/HippocampAI/pull/66), [#67](https://github.com/rexdivakar/HippocampAI/pull/67) | CI integration checks pass on all four PRs; merge awaits user unlock/confirmation |
| 2 | Remote integration verification against provided Qdrant/Redis | High | DONE | Isolated namespace `phase1int-20261225`, DB15; baseline remote collections 0; cleaned 55 test-created collections (incl. fixed `hippocampai_sessions`, `hippocampai_bitemporal_facts`, random `test_facts_*`/`test_prefs_*`) | — | 58 integration tests passed (3m16s); Qdrant 0 collections + Redis DB15/DB14 empty after cleanup; DB0 untouched | — | — | — |
| 2 | Establish performance/quality baseline with provided Redis/Qdrant | High | PENDING | Remote integration verification complete; benchmark runner still requires isolated local GitHub Actions services and historical comparative baseline remains prior-session evidence only | — | — | — | — | Reproducible benchmark capture and dependency audit pending; SonarQube gate details/token if needed |

## Research baseline and priorities (from user research session)

- **Competitive baselines:** synthetic/harness comparisons run against Mem0 OSS and LangGraph (LangGraph used a nonpersistent in-memory store; latency comparisons are approximate due to different CPU hosts). Zep/Graphiti, Letta, and additional memory frameworks are planned targets, not yet benchmarked.
- **Measured historical baseline before retention fixes:** Evidence Recall@5 33.3% (HippocampAI) vs 77.1% (Mem0/LangGraph); MRR@5 0.239 vs 0.638; P50 61.37 ms vs 13.46/13.63 ms; P95 68.79 ms vs 17.82/15.26 ms; ingestion 17.34/s vs 68.37/89.73/s on the 48-question smoke workload. These are historical measurements, not current claims.
- **Post-fix smoke baseline reported in the session:** 91.7% evidence recall@5 on the same 48-question workload (Mem0/LangGraph 77.1%), still slower; Rust RRF parity passed but did not beat Python heap at 1k/10k candidates, so native acceleration remains experimental and only eligible with measured end-to-end evidence.
- **Priority order:** correctness and retention first; retrieval intelligence (routing, hybrid fusion, reranking, temporal/multi-hop); temporal truth maintenance and lifecycle; lean infrastructure (Qdrant + SQLite/optional PG/Redis/Celery) and model-agnostic provider contracts; reproducible competitive benchmarks and public reports only from verified commits.
- **Benchmark/eval expansion:** LoCoMo, LongMemEval/V2, synthetic retention, contradiction, multi-hop, tenant isolation, concurrency, and 1k/10k/100k/1M scale tiers. Report Recall@5, Hit@5, MRR, nDCG, P50/P95/P99, throughput, storage amplification and operation counts with provenance.
- **Differentiators to build:** higher retrieval quality with fewer LLM calls, verified retention without accidental loss, time-aware explainable memory, low-cost self-hosted operation, transparent reproducible metrics.
- **Ethics/accuracy guardrails:** do not present targets as achieved; do not claim superiority without matched, reproducible runs; distinguish mocked contract tests from live integrations; avoid adding Rust/compiled components without measured benefit.

## Environment / resources

- Remote Qdrant: `http://100.86.120.52:6333` — `/healthz` and `/readyz` OK; API key supplied via local gitignored `.env` (never commit or print it). `/collections` accessible and currently returns **0 collections**.
- Remote Redis: `100.86.120.52:6379` with provided password in local `.env`; DB15 and DB14 empty, DB0 has 3 existing keys (do not touch DB0). Restrict test runs to DB14/DB15 and clean only test-created keys/collections.
- Local disposable Qdrant 1.20.4 at `127.0.0.1:6333` was stopped and removed after local verification completed; temporary worktrees cleaned up.
- Use unique `QDRANT_TEST_NAMESPACE`, `COLLECTION_FACTS`/`COLLECTION_PREFS` and Redis DB15 for isolated remote runs; delete only collections created by the test namespace. Never modify existing collections or DB0.
- Auth/DB tests use fakes/local SQLite where possible; real PostgreSQL/Celery integration requires a disposable environment.

## Next actionable tasks

1. Address any CI/review findings on PRs #64–#67 and request user confirmation/unlock/merge of those PRs.
2. Phase 2 baseline profiling, dependency audit and reproducible benchmark capture against provided Redis/Qdrant.
3. Continue Phase 3 storage/runtime isolation (`SQLite` auth/account/audit metadata, local cache, durable jobs), preserving backward compatibility and reviewing the old `feature/UI_enhancements` SQLite/auth work selectively before reuse.
4. Verify and remove remaining duplicate modules only after contract/test verification (candidate: duplicate memory-health implementations).
