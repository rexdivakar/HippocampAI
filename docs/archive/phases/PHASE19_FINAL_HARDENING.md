# Phase 19 final hardening batch (2026-12-26)

Final implementation batch on `main` after Phases 1–18 were merged.

## What changed

### 1. Remote MCP transport auth and tool scopes

- Added static bearer-token ASGI middleware (`mcp_auth.py`) for remote MCP
  transports (`streamable-http` / `sse`), using constant-time token comparison.
- `build_remote_app` refuses non-loopback binds without `MCP_AUTH_TOKEN`; when
  set, every request requires `Authorization: Bearer <token>`.
- `build_server`/CLI support `--read-only` (`MCP_READ_ONLY`) and
  `--allowed-tools` (`MCP_ALLOWED_TOOLS`) with validation and intersection;
  stdio remains default and backward compatible.

### 2. Durable job history retention and pruning

- `SQLiteJobQueue.prune_terminal_jobs(older_than_seconds, now, statuses)` deletes
  aged completed/failed/cancelled/dead-letter rows only, preserving pending and
  recent jobs and validating non-negative windows.
- `BackgroundTaskManager` adds `prune_jobs` durable task and recurring
  `maintenance:prune_jobs`, configured by `JOBS_RETENTION_DAYS` (30) and
  `JOBS_PRUNE_INTERVAL_SECONDS` (86400), wired through lifespan/status/env.

### 3. Request correlation in audit records

- `AuditLogger.log` attaches the active `X-Request-ID` correlation value to
  sanitized metadata (`request_id`) when present and no explicit value was
  supplied; explicit caller values are preserved.

### 4. Adaptive retention utility/novelty preservation

- `RetentionPolicy` adds `min_utility_score` / `min_novelty_score` fields and
  deterministic `explain` reasons (`utility_score_preserved`,
  `novelty_score_preserved`, `*_unknown` safe-keep when metadata is absent).
- Manager create/update, SDK/async SDK, service, REST create/update models and
  persistence handle the new fields.

### 5. Quarantine/trust controls

- `Memory.is_quarantined` and `is_active_payload` recognize quarantine flags in
  metadata/trust records; retrieval hides quarantined memories.
- `MemoryClient`/`AsyncMemoryClient`/`MemoryManagementService` expose
  `quarantine_memory` and `release_memory`; listings hide quarantined memories
  by default with `include_quarantined` opt-in.
- New owner-checked lifecycle routes:
  `POST /api/lifecycle/memories/{id}/quarantine` and
  `POST /api/lifecycle/memories/{id}/release`.

### 6. Backend capability matrix

- New admin-only `GET /api/diagnostics/capabilities` reports deployment
  profile, database/cache/jobs/LLM/retrieval/security/feature modes without
  keys, passwords, IDs, or memory content.

### 7. Retrieval diversity caps

- `HybridRetriever` supports deterministic `max_per_session` / `max_per_type`
  caps (config `RETRIEVAL_MAX_PER_SESSION` / `RETRIEVAL_MAX_PER_TYPE`, default 0
  disabled) with per-call override; client/service wiring passes config.

### 8. Release docs

- Added `CHANGELOG.md`, `docs/RELEASE_CHECKLIST.md`,
  `docs/ADR/0001-memory-engine-architecture-and-backends.md` and updated
  `.env.example` / MCP docs.

## Local verification

- New tests (`tests/test_phase19_final_hardening.py`): **15 passed**
  covering job pruning/task/schedule, audit request_id, retention utility/
  novelty, quarantine service/route/payload, MCP bearer auth/remote token
  enforcement/read-only/allowed tools, retrieval diversity caps, capability
  matrix secret exclusion, and config env overrides.
- Targeted suites (`test_phase11_background_worker.py`,
  `test_phase12_security_limits_redaction.py`,
  `test_phase13_service_lifecycle_api.py`,
  `test_phase14_scheduled_maintenance.py`, `test_public_memory_contract.py`):
  **42 passed** (**57 combined**).
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1078 passed, 20 skipped, 58 deselected**
  in 611.34s.
- After a small lifespan state wiring patch (background manager/prometheus
  exposure for capabilities), targeted suites re-ran: **28 passed**
  (`test_phase19_final_hardening.py`, `test_phase14_scheduled_maintenance.py`,
  `test_public_memory_contract.py`).
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining external/blocked gaps

- Live Docker Compose standalone/distributed runtime and live PostgreSQL
  migration/backup/outbox/lifecycle adapter validation remain blocked locally
  (no Docker engine/disposable PostgreSQL).
- Live external provider endpoint validation (vLLM/SGLang/OpenRouter/Groq/
  Anthropic/OpenAI streaming) requires operator credentials/endpoints.
- Celery/RQ worker lease parity, native PostgreSQL outbox/lifecycle adapters,
  FTS5/sparse retrieval evaluation, OTel/Langfuse exporters, frontend ESLint/
  E2E/accessibility test tooling, licensed benchmark dataset runs
  (LongMemEval/LoCoMo) and release publishing approval remain open and are
  tracked in `docs/GAP_REGISTER.md` / `docs/RELEASE_CHECKLIST.md`.
