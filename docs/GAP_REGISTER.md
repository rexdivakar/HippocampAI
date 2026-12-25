# Gap register against ChatGPT production-hardening review

Baseline verified on `main` at `6cafa27` (Phase 4 merged; Phase 5 PR [#71](https://github.com/rexdivakar/HippocampAI/pull/71) open).
Status values: **FIXED/VERIFIED** (implemented and locally tested), **PARTIAL**
(existing/implemented path with material gaps), **OPEN** (not implemented or
not validated). Evidence points to tests/docs/PRs; no claim is made for
unexecuted checks. Severity reflects production risk/scope impact.

## Repository baseline and PR gaps

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| BASE-1 | Info | Reconciliation started from historical main; open branches/PRs needed audit | repo/git history | **FIXED/VERIFIED**: PRs #64–#69 merged; no open PRs at Phase 4 start; baseline `56a2506` | Old `feature/UI_enhancements` still unreconciled; do not delete unreconciled work |
| BASE-2 | High | Stale misleading docs claiming 100% production readiness | `docs/DEPLOYMENT_READINESS_REPORT.md`, README claims | **PARTIAL**: historical disclaimer added; gap register created | Rewrite/revalidate all docs claims, especially performance/provider/deployment claims |

## Architecture, deployment and packaging (review sections 3, 17, 18)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| ARCH-1 | Critical | API forced PostgreSQL + Redis even for standalone use | `auth/db.py`, `schema_sqlite.sql`, `async_app.py`, config | **FIXED/VERIFIED Phase 3/4**: SQLite WAL metadata, local cache/rate limiter, SQLite durable jobs, profile validation; local E2E with no PG/Redis passed | — |
| ARCH-2 | High | Deployment profiles were implicit and unvalidated | `deployment/profiles.py`, `config.py`, compose files | **FIXED/VERIFIED Phase 4**: `DEPLOYMENT_PROFILE=auto/embedded/standalone/distributed` with startup validation, warnings and CLI `profile`; 16 new tests + E2E | Docker runtime not locally tested (no Docker engine); distributed profile still warns SQLite jobs need single worker |
| ARCH-3 | High | `compose.core.yml` omitted DB/profile env, so API ignored PostgreSQL/Redis expectations | `compose.core.yml`, `docker-compose.yml` | **FIXED/VERIFIED** config/YAML checks: explicit distributed profile, PG/Redis env; docker-compose defaults aligned | Compose runtime up/core-compose CI still must validate on PR |
| ARCH-4 | High | Packaging extras drift (`all` missed SaaS/MCP/heavy extras) and undeclared direct imports | `pyproject.toml`, `uv.lock` | **FIXED/VERIFIED**: numpy/networkx direct deps; `all` superset of saas + mcp/parquet/postgres/rq/croniter/duckdb/alembic/sqlalchemy; lightweight extras added; wheel/sdist built and metadata inspected | Framework extras (LangChain/LlamaIndex/CrewAI/AutoGen/PydanticAI) intentionally remain documented-install rather than locked extras; fresh install test of each extra not run |
| ARCH-5 | Medium | CLI/package entrypoints pointed at legacy `api.app` | `pyproject.toml`, `cli/main.py` | **FIXED/VERIFIED**: `hippocampai-api` → async_app; `hippocampai-metadata` added; CLI `api` lazy-imports async_app | Legacy `api.app` still exists for compatibility; docs/scripts referencing it need cleanup |
| ARCH-6 | High | Local cache is unbounded in memory; durable jobs lack multi-worker leases/dead-letter admin | `storage/local_store.py`, `jobs/queue.py`, `background_tasks.py` | **PARTIAL**: TTL cache + job retry/backoff/recurrence/recovery/stats tested; bounded growth and lease/dead-letter guarantees missing | Add LRU/max-size/write-through limits; add lease heartbeat + dead-letter API; distributed Celery/RQ worker integration not wired to BackgroundTaskManager |
| ARCH-7 | Medium | No capability-detection contract for optional backends | deployment/config | **PARTIAL**: profile validation + backend name/status endpoints expose cache/job mode | No unified capability matrix endpoint; missing feature detection for vector/embedding/workers |
| ARCH-8 | Low | Stale Alembic migration files remain parallel to new migration runner | `alembic.ini`, `alembic/**`, `saas` extras | **OPEN**: replacement `hippocampai-metadata` runner implemented and tested on SQLite | Reconcile/remove/deprecate Alembic files without discarding contributor history; test against live PostgreSQL and add incremental migration example |
| ARCH-9 | Low | Legacy `api.app` lacks lifespan SQLite/cache/job init | `api/app.py` | **PARTIAL/OPEN**: documented gap; compose/Dockerfile point at async_app | Retire or bridge legacy app; update USER_GUIDE/scripts |

## Data integrity, migration, recovery (review section 4)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| DATA-1 | High | Auth metadata SQLite path lacked translations, transactions, versioning, backup | `auth/db.py`, `schema_sqlite.sql` | **FIXED/VERIFIED**: adapter/WAL/FK/busy timeout/atomic params/RETURNING/transactions/views; full AuthService CRUD + audit tests; local E2E | — |
| DATA-2 | High | Existing metadata DB migration adoption and rollback safety | `deployment/metadata.py`, CLI | **FIXED/VERIFIED SQLite**: baseline `0001`, dry-run, adopt complete existing DB, refuse partial DB, destructive rollback opt-in, re-migrate; tests + E2E | PostgreSQL runner implemented with asyncpg but not locally run against live PG; no incremental migrations beyond baseline; no Alembic compatibility shim |
| DATA-3 | High | Coordinated metadata backup/restore and safe overwrite | `deployment/metadata.py`, CLI, `docs/BACKUP_RECOVERY.md` | **FIXED/VERIFIED SQLite**: online SQLite backup for auth+jobs, SHA-256 manifest, integrity checks, pre-restore safety copies, force guard; tests + E2E | PostgreSQL pg_dump/WAL automation, Qdrant snapshot coordination, graph/Redis backup orchestration not automated |
| DATA-4 | Critical | No transactional outbox between metadata DB and Qdrant; partial-write recovery/orphan detection incomplete | memory service, audit/auth/storage | **OPEN**: existing IDOR/retention tests and crash tests cover parts; no outbox/idempotency keys/optimistic concurrency end-to-end | Implement outbox/compensation, idempotency keys, version-aware mutation contract, orphan detection/reconciliation jobs and crash-recovery tests |
| DATA-5 | High | Existing PostgreSQL/Redis data migration to standalone SQLite not implemented | deployment | **OPEN** | Export/import migration path, dry-run reports and rollback tests |
| DATA-6 | Medium | Memory export/import and versioning exist but not audited for rollback/partial failures | `portability/*`, `versioning/*`, memory service | **PARTIAL** | End-to-end export/import/rollback tests with SQLite/Qdrant and deletion of partial writes |

## Memory lifecycle, truth, forgetting, consolidation (sections 5–7, 9)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| LIFE-1 | High | Selective deterministic retention policy + explainability incomplete; module-level features exist (`pipeline/*`, lifecycle/sleep phase) | models/search.py, retention/policies.py, client.py, pipeline modules | **PARTIAL/FIXED Phase 5 slice**: `RetentionPolicy.explain` deterministic reasons; pinned/protected metadata+tags never auto-deleted; min confidence/importance/access/tags thresholds; manager decisions/protected/failed counts; SDK create/list/delete/apply/statistics with cleanup callback; dry-run tested | Novelty/duplication/provenance/future-utility scores, persisted policies, scheduled workers and API-service retention endpoints still OPEN; broader lifecycle evidence preview remains |
| LIFE-2 | High | Truth maintenance/bi-temporal support exists but current-state retrieval enforcement/conflict UX needs systematic audit | pipeline/truth_maintenance.py, client.py, bitemporal store/tests | **PARTIAL/FIXED Phase 5 slice**: TMS inactive IDs, recall excludes retracted/suspended/contradicted with bounded extra candidates to preserve top-k, update syncs belief text/confidence, delete purges belief/links/text; bitemporal retraction tests remain green | Persistent TMS storage/restart, API-service TMS wiring, contradiction UX and poisoning/trust controls remain OPEN |
| LIFE-3 | Critical | Verifiable forgetting across caches/graphs/derived summaries/jobs/exports/backups incomplete | client.py, knowledge_graph.py, session_manager.py, truth_maintenance.py, feedback_manager.py, prospective_memory.py, versioning, retention/policies.py | **PARTIAL/FIXED Phase 5 slice**: SDK delete/forget/expire/retention invalidates Qdrant, BM25 corpus, KV cache, live+persisted graph/orphan derived nodes, TMS belief/links/text, session summary/facts/entities/counters, feedback, prospective links, multi-agent transfers, version snapshots; content-free deletion audit; local E2E 31 checks + 7 unit tests | Qdrant snapshots/Redis backups/audit backups/exports/provenance/telemetry, bi-temporal fact linkage, backup-expiry automation, soft-delete/tombstone distinction and API-service graph/TMS/session cleanup remain OPEN |
| LIFE-4 | High | Consolidation/forgetting policies lack preview/provenance guarantees at scale | consolidation/sleep phase | **PARTIAL**: existing consolidation/decay tests pass; auto destructive consolidation default off | Evidence-preserving merge, episodic→semantic promotion, adaptive retention, dry-run preview and no-hallucination tests |

## Retrieval and performance (sections 8, 14, 15)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| RET-1 | High | Retrieval pipeline lacks bounded keyword/indexed policy and advanced ranking controls | retrieval/BM25/graph/context | **PARTIAL**: Phase 2 measured baseline/profile (Recall@5 mean 0.9444; P95 mean 69.57 ms; ingest mean 11.68/s); Phase 1 context integrity/focus/TMS improvements merged | FTS5/sparse-vector evaluation, adaptive top-K, routing/diversity/multi-hop budgets, candidate concurrency/backpressure; no optimization applied yet beyond profile direction |
| PERF-1 | Medium | Quantitative targets not demonstrated | docs/PHASE2_BASELINE.md | **OPEN/TARGET NOT MET**: retrieval P95 baseline 69.57 ms > 50 ms target; ingestion P95, CPU/RAM/cache-hit/embedding/LLM counts not fully measured; context token reduction not measured | Add resource/token/cost instrumentation and matched before/after runs at representative scales |
| BENCH-1 | Medium | Benchmark credibility/coverage partial | `bench/*`, workflows | **PARTIAL**: pinned deterministic smoke baseline/workflow, reproducible artifacts, locked deps; no published superiority claim | MemoryAgentBench, LongMemEval/LoCoMo local runs with licenses, temporal/contradiction/forgetting/poisoning/tenant/crash/concurrency/cost suites; Mem0/Zep/Letta/LangGraph matched runs |

## Security, providers, API/SDK/MCP, frontend, observability (sections 10–13, 16)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| SEC-1 | Critical | Fail-open auth, tenant route gaps, admin/session/Socket.IO weaknesses | api middleware/routes/websocket/frontend | **FIXED/VERIFIED Phase 1**: fail-closed auth, centralized tenant binding, admin checks, ID-only ownership, Socket.IO API-key binding; 17 security tests + integration suite passed; docs/AUTHORIZATION_BASELINE | Zero-leakage regression remains a release gate; ongoing route additions must use same helpers |
| SEC-2 | High | Rate limiting/auth throttling and local cache single-process; password/default-secret/brute-force hardening | auth/rate_limiter, config, CLI | **PARTIAL**: LocalRateLimiter tested; profile warns default PostgreSQL password; configured default auth disabled for local mode | Enforce non-default secrets in distributed profile, rate-limit login/token endpoints, unlock/protected deployment secrets guidance and tests |
| SEC-3 | High | SSRF/webhook redirect limits, request size bounds, poisoning/quarantine/procedural trust, sensitive logging not fully audited | triggers/adapters/procedural/api | **OPEN**: existing input validation/sanitization partial | Threat model + SSRF/redirect tests, body limits, poisoning provenance/quarantine, procedural trust gates, log redaction tests |
| SEC-4 | High | Dependency advisories remain in constrained major packages | `uv.lock`, deps | **PARTIAL**: lock refresh reduced 110 advisories/16 packages → 14 records/4 packages (pillow no fix; pytest/sentence-transformers/transformers major-version blockers) | Dedicated compatibility/benchmark migration PR; track Pillow upstream fix |
| PROV-1 | High | Provider-agnostic coverage and resilience partial | adapters/factory/config | **PARTIAL**: OpenAI/Anthropic/Groq/Ollama/OpenAI-compatible factory present; no-LLM mode verified; core works without LLM (E2E) | Validate vLLM/SGLang/OpenRouter/DeepSeek/Qwen custom endpoints; capability detection/fallback/circuit breaker/streaming/cost accounting tests; remove unused `ollama` extra only after review |
| API-1 | High | API/SDK/MCP contract parity, MCP auth/scopes, pagination/idempotency incomplete | api/async_app/sdk/mcp | **PARTIAL**: Phase 1 auth/tenant routes, Phase 3 admin/usage/audit mounted; packaging entrypoints fixed | MCP protocol/auth/tenant tests; async/sync parity audit; OpenAPI schema/error contracts; pagination/idempotency |
| UI-1 | Medium | Frontend observability/memory-inspection panel and accessibility/E2E tests incomplete | `frontend/**` | **OPEN/PARTIAL**: existing frontend build passed in Phase 1; no new UI features | Memory inspection console, lifecycle/provenance/contradiction/job/provider views, accessibility, frontend E2E |
| OBS-1 | Medium | Observability lacks OTel/Langfuse/correlation/retrieval-stage and cost/storage metrics | monitoring/telemetry | **PARTIAL**: existing Prometheus/telemetry, durable job stats, structured audit | OpenTelemetry/Langfuse optional integration, request correlation IDs, stage latency/cache/storage/provider cost metrics, sanitized content defaults |

## Code quality, CI, acceptance and deliverables (sections 17–21)

| ID | Severity | Finding / root cause | Affected files | Implementation / validation status | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| QUAL-1 | Medium | Dead legacy modules and duplicate/stale docs | repo | **PARTIAL**: 3 unused modules removed (PR #65); new gap/deployment docs added | Continue verified cleanup (duplicate memory-health, stale docs); do not remove public APIs without analysis |
| CI-1 | High | CI must validate standalone/distributed/migration/rollback/wheel | workflows | **PARTIAL**: existing CI matrix, integration, core-compose, security, comparison and build workflows; Phase 4 local tests cover migration/rollback/profile/wheel; compose config validated locally without Docker | Docker-compose runtime + standalone/distributed deployment jobs and migration/rollback/package-install checks not yet added to CI |
| ACC-1 | High | Acceptance gates | all | **PARTIAL**: zero known cross-tenant leakage in current tests, auth bypass tests pass, core starts without PG/Redis and basic memory works without LLM (local E2E), existing enterprise config preserved; CI checks pending on Phase 4 PR | Deleted-memory resurfacing graph/summary paths, migration/crash loss guarantees, coverage targets (core >90%, overall >85%) unmeasured; performance targets unmet as noted |
| DEL-1 | Medium | Required deliverables | docs | **PARTIAL**: baseline, gap register, security baseline, architecture docs/tracker, deployment/migration/backup docs, Phase 5 forgetting/truth/retention docs, benchmark baseline/artifacts, dependency audit, PR links in tracker | Formal ADRs per decision, updated README/CHANGELOG for final release, remaining risks tracked in this register |

## Immediate priorities after Phase 4

1. Reconcile legacy Alembic and legacy `api.app`; validate PostgreSQL migration runner and backups against a disposable PostgreSQL server.
2. Add bounded local cache limits and multi-worker-safe job leases/dead-letter handling (or enforce Celery/RQ for distributed).
3. Implement transactional outbox/reconciliation and end-to-end forgetting lineage tests across caches/graphs/summaries/backups.
4. Add CI jobs for Docker standalone+distributed E2E, migration/rollback, wheel fresh-install extras, and security/SSRF/poisoning regressions.
5. Then continue roadmap phases 5–9 (retention/truth/forgetting intelligence, retrieval optimization, providers/SDK/MCP, frontend, final benchmarks/release).
