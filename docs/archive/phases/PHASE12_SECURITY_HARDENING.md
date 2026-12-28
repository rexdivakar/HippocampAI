# Phase 12 security limits, login throttling and log redaction (2026-12-26)

Security bounding slice stacked on Phase 11 (`feat/phase11-background-worker-hardening`).

## What changed

### 1. Request body size limits

- New pure ASGI `BodySizeLimitMiddleware` rejects HTTP request bodies larger
  than `MAX_REQUEST_BODY_BYTES` (default 10 MiB) with HTTP `413` and a JSON
  `{"detail": "...", "error": "Payload Too Large", "max_bytes": N}` body.
- Checks declared `Content-Length` early and buffers/replays streamed requests
  up to the limit, so missing/chunked/forged length cannot bypass the cap.
  Websocket/non-HTTP scopes pass through unchanged.
- Registered outermost on the async app (outside auth/tenant parsing) so huge
  bodies are rejected before authentication middleware reads JSON payloads.

### 2. Login/session-validation throttling and secret enforcement

- Added `LoginAttemptLimiter` (`auth/rate_limiter.py`) with hashed
  IP+identifier keys, Redis-backed counters when shared Redis is configured,
  and bounded in-process fallback for standalone nodes.
- Admin login now checks the limiter before credentials, records failures,
  returns `429` + `Retry-After` once `AUTH_LOGIN_MAX_ATTEMPTS` (default 5 per
  `AUTH_LOGIN_WINDOW_SECONDS`=300s) is reached, resets on success, and writes
  `login_failed`/`rate_limit_exceeded` audit events.
- `/auth/validate` applies the same limiter to failed session/API-key
  lookups, resets on success, and returns `429` + `Retry-After` when throttled.
- API lifespan wires the Redis/local limiter from config; distributed profile
  validation now treats the default `hippocampai_secret` PostgreSQL password
  as an error rather than a warning.

### 3. Secret redaction for audit and structured logs

- New `utils/redaction.py`: `redact_secrets` (Bearer tokens, key=value
  credential assignments, provider key patterns) and recursive
  `redact_value` (sensitive mapping keys such as password/api_key/token/
  authorization while preserving metrics like `tokens_used` and normal text).
- `AuditLogger.log` redacts descriptions, error messages, old/new values and
  metadata before persistence/logging; caller mappings are not mutated.
- `CustomJsonFormatter` redacts formatted JSON log records (messages, extras,
  exception messages) including sensitive keys.

## Local verification

- New tests (`tests/test_phase12_security_limits_redaction.py`): **14 passed**
  covering declared/chunked 413 limits, middleware registration, local+Redis
  login limiter behavior/key hashing, admin login throttling/audit/reset and
  non-admin failures, session validation throttling/reset, string/mapping/
  audit/structured-log redaction, config env overrides and distributed
  default-password rejection.
- Targeted suites (`test_deployment_metadata.py`, `test_sqlite_auth.py`,
  `test_security_phase1.py`, `test_public_memory_contract.py`): **55 passed**
  (**69 combined**).
- Local script (`scripts/verify_phase12_local.py`): **10 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1021 passed, 20 skipped, 58 deselected**
  in 692.96s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; provided
  remote Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Poisoning/quarantine/procedural trust gates, broader log-redaction
  regression coverage across all provider/trigger log paths, API key rotation/
  expiry hardening and helper-script default-secret cleanup remain open.
- MCP remote auth/scopes, distributed Celery/RQ parity, live PostgreSQL
  outbox/lifecycle/migration validation, API lifecycle wiring, retrieval
  optimization, provider streaming/circuit-breaker/cost accounting, frontend
  console, observability, benchmarks and CI/SBOM/coverage/release gates remain
  tracked in `docs/GAP_REGISTER.md`.
