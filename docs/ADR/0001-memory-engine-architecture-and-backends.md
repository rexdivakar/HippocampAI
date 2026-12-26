# ADR 0001: Qdrant-authoritative memory engine with lean pluggable backends

- Status: Accepted
- Date: 2026-12-26
- Owners: hippocampai-maintainers

## Context

HippocampAI serves autonomous-agent memory through SDK, REST API, MCP and a
frontend. Earlier iterations mixed Python in-process state, PostgreSQL/Redis
requirements, Celery and in-memory stores, which made standalone operation
heavy and recovery semantics unclear.

## Decision

1. **Qdrant is the authoritative memory store** for vectors and memory payloads;
   payloads carry tenant (`user_id`) scope, lifecycle metadata and trust flags.
2. **SQLite is the default metadata backend** for standalone deployments
   (auth/audit, durable mutation outbox/tombstones/versions, lifecycle state,
   durable background jobs). PostgreSQL is optional for distributed deployments;
   PostgreSQL adapters/migrations remain subject to live PG validation.
3. **Redis is optional acceleration/coordination** (cache, rate limiting, Celery
   broker). Standalone uses bounded process-local TTL/LRU cache.
4. **Durable side effects use SQLite outbox/tombstones/entity versions** with
   idempotent replay, compensation and orphan purge; this is eventual consistency,
   not cross-database ACID. Background jobs use leases, heartbeats, fencing
   tokens and dead-letter triage.
5. **LLM is optional** (`LLM_PROVIDER=none`); pipelines degrade to deterministic
   heuristics. Provider selection is operator config with cloud consent, URL/key
   validation, circuit breakers, streaming and explicit fallback chains.
6. **Security boundary is centralized**: auth middleware (API key/scopes/admin),
   tenant ownership checks, request body limits, login/session throttling,
   redacted structured/audit logs, request correlation IDs and SSRF-safe webhooks.
7. **Public SDK contracts are additive** and locked by
   `tests/test_public_memory_contract.py`; core imports remain lightweight.
8. **Never silently mix embedding models/dimensions**; migration is explicit.

## Consequences

- Standalone deployments can run with Qdrant + SQLite (+ local cache) and no
  external Redis/PostgreSQL/LLM.
- Cross-store writes are explicitly eventually consistent and require scheduled
  reconciliation maintenance.
- Distributed parity (PostgreSQL outbox/lifecycle adapters, Celery/RQ lease
  parity, live PG/Docker validation) is tracked as future work rather than
  assumed complete.
- Operations/frontend diagnose healthy vs failed jobs, dead letters,
  consistency status and retention via admin/owner-scoped APIs.
