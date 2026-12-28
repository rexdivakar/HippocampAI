# Phase 20 — Security review remediation, deployment, retrieval and migration hardening

This phase addresses the actionable findings from the external code/security
review against `main` at `69edadf`, while keeping Phase 1–19 tenant-isolation and
public SDK contracts intact.

## Security and tenant isolation

- **Lifecycle ownership** — `MemoryManagementService.get_memory_temperature` and
  `migrate_memory_tier` now require the caller's `user_id`; foreign memories look
  missing (404). `/v1/lifecycle/temperature/{memory_id}`,
  `/v1/lifecycle/migrate` and `/v1/lifecycle/stats` verify actor ownership (or
  admin global access) instead of trusting request identifiers.
- **Monitoring tenant scoping** — `/v1/monitoring/events`, `stats`,
  `access-pattern`, `access-patterns` and `health-history` derive the tenant from
  the authenticated principal; global views require admin. Memory-ID monitoring
  endpoints verify memory ownership.
- **Socket.IO authorization and revocation** — `subscribe_space` requires
  active space membership (owner/collaborator via agent ownership resolution);
  `subscribe_agent` requires agent ownership; every subscription event
  revalidates the API key; state/error handling covers authenticated and
  disconnected sockets. Admin revoke/delete/rotate key routes disconnect all
  active sockets bound to the key via `disconnect_api_key_connections`.
- **Auth route contract** — `async_app` mounts `auth_routes`; `/auth/validate`
  and `/auth/signup` are the only public auth routes. Signup is disabled when
  authentication is enabled; validation requires a matching real API key when
  `auth_service` is present. The frontend no longer synthesizes placeholder
  tokens, stores real credentials correctly, and treats a stored `user_id` as
  the authentication state.
- **API scopes** — read-only POST operations (recall/query/context/conflicts/
  health/monitoring/observability/temporal/predictions/intelligence/healing
  read endpoints) require `memories:read`, while body `user_id` checks still
  enforce tenant matching.
- **Evidence hygiene** — removed tracked `data/users.duckdb*` and added ignore
  rules; test-only fake redaction tokens no longer match secret scanners and
  historical false-positive fingerprints are documented in `.gitleaksignore`.

## Deployment, frontend and CI

- `docker-compose.yml` defaults to `USER_AUTH_ENABLED=true`, `ALLOW_CLOUD=false`,
  required `POSTGRES_PASSWORD`/`REDIS_PASSWORD`/`QDRANT_API_KEY`/Flower/Grafana
  secrets, Redis `requirepass`, Qdrant `v1.20.4`, and loopback-only published
  ports. PostgreSQL/Qdrant/Redis are internal-network only.
- `compose.core.yml` requires `CORE_REDIS_PASSWORD` and passes it through
  `REDIS_URL`, Redis `--requirepass` and authenticated health checks.
- `frontend/Dockerfile` builds the Vite bundle in a Node stage and serves it with
  a non-root nginx runtime on port 8080; `nginx.conf` proxies `/api`, `/v1`,
  `/auth`, `/health` and `/socket.io` without stripping prefixes. CI builds the
  audit stage separately so `npm audit` still runs against installed packages.
- `.env.example` no longer contains weak deployable secrets and uses secure
  compose defaults.
- Mypy, Zizmor, Gitleaks, actionlint, pip-audit and Trivy are blocking.
  Mypy uses a documented baseline (`mypy.ini`); pip-audit/Trivy use narrow
  allowlists (`.pip-audit-ignore`/`.trivyignore`) containing only unfixed
  upstream advisories. Zizmor findings were fixed (checkout credential
  persistence, self-repository workflow reuse) with a scoped, justified inline
  ignore for the guarded `workflow_run` SonarQube trigger (workflow since removed
  in Phase 27 CI streamlining because it was report-only and external-service dependent).

## Dependencies and Python baseline

- `sentence-transformers` raised to `>=5.6,<6.0` (fixes critical RCE advisory),
  direct `transformers>=5.25,<6.0` (fixes the fixed HIGH advisories), and
  `requires-python >=3.11` (Python 3.10 is EOL and blocked the secure Pillow
  resolution). `uv.lock` resolves sentence-transformers 5.7.0, transformers
  5.27.1, filelock 4.7.0, dnspython 2.9.2 and drops vulnerable Pillow.
- CI Python matrix is 3.11/3.12. Remaining allowlisted advisory: transformers
  `CVE-2026-80047` (no fixed release published at audit time).
- Embedder/reranker loading prefers already-cached local model snapshots
  (`local_files_only=True`) before touching the Hub, preventing sentence-
  transformers 5.x Hub metadata rate-limits/timeouts during repeated client
  initialization; uncached models still download normally.

## Retrieval

- Per-tenant bounded LRU BM25 cache (`BM25_MAX_TENANTS`, default 32) prevents
  cross-tenant switching from rebuilding indexes; legacy `bm25_facts`,
  `bm25_prefs`, `corpus_facts`, `corpus_prefs` attributes continue to mirror the
  active tenant for compatibility.
- Paginated index rebuilds via `QdrantStore.scroll_all` with configurable page
  size (`BM25_REBUILD_PAGE_SIZE`) remove the 10k-point truncation.
- Cross-encoder reranking is bounded (`RERANK_MAX_CANDIDATES`, default 100) by
  initial fused score.
- Graph-only hits are hydrated from Qdrant independently instead of only
  boosting vector/BM25 candidates.
- Monotonic Redis write versions (`hippocampai:bm25_write_version:{user_id}`)
  invalidate query cache and tenant BM25 caches across workers without
  timestamp-resolution races; scoped corpus updates target cached inactive
  owners.
- `MemoryManagementService.recall_memories` offloads synchronous retrieval to a
  worker thread (`asyncio.to_thread`).

## Migration safety and trust gates

- Embedding migration builds **shadow collections** at the new dimension,
  validates completion, then requires explicit cutover; the original
  collections remain backups. Rollback before cutover cleans shadows; rollback
  after cutover restores the old collections/embedder and retains shadows so
  post-cutover writes are not destroyed. API routes add `/cutover` and
  `/rollback`; the frontend exposes both actions.
- Procedural rules pass trust thresholds (`min_confidence`, `min_success_rate`,
  not quarantined) before prompt injection and can be quarantined/released via
  owner-checked routes.

## Telemetry exporters and benchmarks

- Explicit OTLP/HTTP exporter maps memory traces, events, LLM invocations and
  upstream attempts to OTLP JSON with deterministic hex IDs and typed
  attributes (`client.export_telemetry_otlp()`), plus Langfuse OTLP helper
  (`client.export_telemetry_langfuse()`); no background network calls unless
  invoked or configured.
- Added `bench/scalable_retrieval.py` for configurable multi-tenant keyword
  cache benchmark tiers (`--tenants`, `--memories`, `--queries`), CI runner
  `bench/ci_scalable_benchmark.py`, graph renderer
  `scripts/render_phase20_scalable_report.py`, and benchmark-results publication
  wiring in `qdrant-cloud.yml` (workflow since removed in Phase 27 CI
  streamlining; benchmark publication now uses actual datasets only).

## Branch reconciliation note

`origin/feature/UI_enhancements` remains a stale 9.5k-line legacy branch; the
usable SQLite/dual-DB/Frontend improvements were already reconciled into Phase 3
and later phases without overwriting hardened auth/retention work. It is not
merged wholesale; any remaining UI ideas should be re-applied incrementally.

## Verification

- Phase 20 tests: **32 new unit tests** across `tests/test_phase20_security_remediation.py`,
  `tests/test_phase20_retrieval_hardening.py`,
  `tests/test_phase20_migration_and_trust.py`, and
  `tests/test_phase20_telemetry_exporters.py` (all passing).
- Combined targeted suites: security/deployment/retrieval/telemetry/migration
  **62 passed**; affected failing-model tests recheck **14 passed**.
- Full local unit suite against disposable local Qdrant v1.20.4:
  **1110 passed, 20 skipped, 58 deselected** in 497s.
- `ruff check .` passed; `mypy src --ignore-missing-imports` passed (237 source files);
  `uv lock --check` passed (234 packages); frontend `npm run build` passed;
  Gitleaks full git history passed; Zizmor passed (`0 findings`, 1 justified
  inline ignore, 37 suppressed baseline); Docker Compose/Core YAML parsed.
- Cleanup verified after tests: local Qdrant stopped/deleted; remote Qdrant
  **0 collections**; remote Redis DB15/DB14 empty; DB0 pre-existing 3 keys untouched.

## Remaining external blockers

- Live Docker Compose and PostgreSQL migration/backup/outbox validation require
  a Docker engine/disposable PostgreSQL host.
- Live provider streaming endpoints and licensed LongMemEval/LoCoMo/
  MemoryAgentBench datasets require operator credentials/data.
- Frontend ESLint/Playwright E2E and full accessibility automation require
  adding/installing frontend dev tooling; `npm run build` is verified.
- Full forgetting of immutable snapshots/exports/backups and provider/live
  OTLP/Langfuse endpoint validation remain release-environment tasks.
