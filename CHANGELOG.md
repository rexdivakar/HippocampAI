# Changelog

All notable changes to HippocampAI. Dates use UTC.

## 2026-12-26

### Added
- Phase 19 final hardening: remote MCP `streamable-http`/`sse` transports with
  bearer-token auth (`MCP_AUTH_TOKEN`), `--read-only`/`MCP_ALLOWED_TOOLS` scopes;
  durable job history pruning (`prune_jobs`, `JOBS_RETENTION_DAYS`); request-ID
  correlation in redacted audit metadata; retention utility/novelty preservation
  thresholds; memory quarantine/release trust controls and lifecycle routes;
  admin capability matrix (`GET /api/diagnostics/capabilities`); retrieval
  per-session/per-type diversity caps.
- Phase 18 operations console (`/operations`) for background jobs, dead-letter
  triage/requeue, consistency status and reconciliation with optional orphan purge.
- Phase 17 provider streaming (`BaseLLM.stream_chat` for OpenAI/Groq/Anthropic/
  Ollama) and explicit `FallbackLLM` chains (`LLM_FALLBACK_PROVIDER/MODEL`).
- Phase 15 per-adapter circuit breakers (`LLM_CIRCUIT_BREAKER_*`) and
  `circuit_open` telemetry classification.
- Phase 14 scheduled lease-fenced `reconcile_mutations` / `retention_policies`
  maintenance jobs; Phase 13 API lifecycle state wiring + `/api/lifecycle/*`
  feedback/TMS/retention routes; Phase 12 request body limits, login/session
  validation throttling, log/audit redaction and distributed default-password
  rejection.
- Phase 11 lease-fenced background worker with heartbeats, fencing tokens,
  graceful lease release, concurrency backpressure and dead-letter admin routes;
  Phase 10 bounded local TTL/LRU cache + durable job leases; Phase 8 durable
  mutation outbox/tombstones/versions/idempotency; Phase 9 durable lifecycle
  state; Phase 7 provider presets/API parity/webhook SSRF guards; Phase 5–6
  forgetting/TMS/retention/consolidation/context/feedback hardening; Phase 3–4
  SQLite standalone runtime, deployment profiles, migrations, backup/restore.

### Fixed
- Stacked branch merge conflicts resolved; duplicate middleware deduplicated and
  final engineering tracker/gap register reconciled with `main`.

## Earlier development
- Initial memory engine, hybrid retrieval (vector + BM25 + RRF + reranker),
  knowledge graph, sessions, bi-temporal facts, procedural/prospective memory,
  consolidation/sleep-phase pipelines, telemetry/tracing, MCP stdio server,
  REST API and React frontend.
