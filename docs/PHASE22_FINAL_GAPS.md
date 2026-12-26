# Phase 22 — Final actionable gap closure

Phase 22 closes remaining code-level gaps that do not require external live
infrastructure, while preserving public SDK/API contracts and the SQLite-first
deployment model.

## Unified fallback telemetry

- `FallbackLLM` now owns one logical `LLMInvocation` across primary and fallback
  provider calls. Provider-level invocation scopes reuse the active invocation
  without prematurely finalizing it, while attempts retain their actual provider,
  model, tokens, latency and error metadata.
- The first fallback attempt is labelled with `fallback_reason`
  (`primary_error` or `primary_empty`); retries of that fallback remain ordinary
  retries. If all providers fail/return empty, the shared invocation finalizes
  with `error_type="all_providers_failed"`.
- Streaming fallback preserves partial-primary non-duplication while still
  sharing the invocation when fallback is used.

## Legacy API compatibility lifespan

- Added shared `api/runtime.py` helpers for deployment-validated cache, metadata
  auth DB pool, auth service, rate/login limiters, audit logger/retention and
  Socket.IO auth configuration.
- `api.app` now has a compatibility lifespan that boots and closes these
  resources for the legacy entrypoint. `async_app` remains the canonical
  runtime; background jobs remain async-app only.
- User-guide and compatibility docs point runtime usage at `async_app`.

## Dependency and migration hygiene

- Removed the unused `ollama` SDK extra/dependency from `pyproject.toml` and
  `uv.lock` (the Ollama adapter uses the built-in `httpx` HTTP client), and
  updated package/dependency docs.
- Marked `alembic.ini`/`alembic/**` explicitly deprecated with
  `alembic/README.md`; `hippocampai-metadata` remains the supported migration
  runner. Live PostgreSQL validation remains external.

## API key lifecycle

- `APIKeyCreate.expires_in_days` is bounded to 1–3650 days (invalid values fail
  validation).
- `AuthService.rotate_api_key` accepts optional `expires_in_days` to renew
  expiry while otherwise preserving metadata; expired keys remain rejected, and
  rotation still disconnects existing Socket.IO connections through the admin
  route.

## Verification

- `tests/test_phase22_final_gaps.py`: 6 passed (fallback stitching for
  success/empty/both-fail/streaming, legacy lifespan bootstrap, API key
  expiry/rotation validation).
- Targeted regression suites (Phase 22 + provider fallback + LLM telemetry +
  SQLite auth + security/observability + public SDK contract): 132 passed.
- Full local unit suite with disposable local Qdrant 1.20.4 and local Redis
  DB15: **1136 passed, 21 skipped, 58 deselected in 514.05s (8:34)**.
- `ruff check .`, `mypy src --ignore-missing-imports` (238 source files),
  `uv lock --check` (233 packages), `actionlint .github/workflows/ci.yml`,
  Gitleaks, and `git diff --check` passed.
- Frontend: ESLint, Vitest 2 files / 6 tests, build, Playwright Chromium E2E
  2 tests, and `npm audit --audit-level=high` (0 vulnerabilities) passed.
- Cleanup verified: disposable local Qdrant/Redis stopped/deleted; ports 6333
  and 6399 closed; remote Qdrant collections 0; remote Redis DB15/DB14 size 0
  (DB0 untouched).

## Remaining external or broader gaps

- Live Docker Compose and PostgreSQL migration/backup/outbox/lifecycle
  validation; distributed Celery/RQ worker lease parity and full MCP job-admin
  parity.
- Live provider streaming/endpoint validation and provider timeout/usage-option
  tuning; licensed benchmark datasets and Letta/Cognee/Zep Cloud comparisons
  (Zep Cloud needs `ZEP_API_KEY`).
- Coverage thresholds, final release approval and optional post-release adapters.
