# Detailed Architecture

This document describes the internal components behind the
[Architecture Overview](ARCHITECTURE.md). It is a design reference for
contributors and operators; configuration defaults are generated in
[CONFIGURATION.md](CONFIGURATION.md) and deployment procedures in
[DEPLOYMENT.md](DEPLOYMENT.md).

## 1. Interfaces and entry points

### Python SDK

- `MemoryClient` is the synchronous embedded client. It reads environment or
  `Config` settings, connects to Qdrant, initializes local or remote metadata,
  lexical, cache and job stores, and exposes `remember`, `recall`, update,
  delete, batch, session, feedback, export/forget, health, lifecycle and
  consolidation operations.
- `AsyncMemoryClient` exposes async equivalents and is used by async services
  and benchmarks.
- `UnifiedMemoryClient` / `RemoteBackend` provide a common interface in remote
  mode over the REST API. `SimpleMemory` / `SimpleSession` provide a
  compatibility surface documented in [QUICK_START_SIMPLE.md](QUICK_START_SIMPLE.md).

### FastAPI REST API

- Canonical async application: `hippocampai.api.async_app:app` (Socket.IO
  wrapped variant `socket_app` for realtime dashboard events). The legacy
  `hippocampai.api.app` remains a compatibility entrypoint without background
  job workers.
- Core routes under `/v1` include memory CRUD/batch/recall/extract, sessions,
  temporal, conflicts, health, provenance, monitoring, lifecycle, context,
  feedback, triggers, procedural/prospective memory, collaboration,
  observability and background jobs. `/api` hosts dashboard, consistency and
  admin/operations routes; `/auth` handles session validation/signup (disabled
  when user authentication is enabled); `/healthz`, `/readyz` and Prometheus
  endpoints expose health.
- Request middleware handles auth/API keys, tenant scoping, body/query limits,
  rate limiting, request IDs, structured logging and CORS. Owner/tenant checks
  prevent cross-user reads and writes; admin routes are disabled by default.

### MCP server

`hippocampai-mcp` exposes memory tools (remember, recall, list, update, delete,
context assembly, feedback and related operations) to MCP hosts over stdio or an
authenticated remote transport. Tool schemas mirror SDK/REST contracts where
applicable; the parity matrix is tracked in [API_PARITY.md](API_PARITY.md).

### React dashboard

`frontend/` is a Vite/React application with login/session handling, memory
search and inspection, knowledge graph, timeline, bi-temporal facts, analytics,
observability, lifecycle/consolidation, operations, policies, migrations and
collaboration screens. It talks to `/v1` and `/api` through Vite proxy or nginx
configuration and keeps API keys in memory rather than local storage.

## 2. Write path

A native `remember` call performs:

1. **Validation and scoping:** normalize user/tenant/agent/session scope,
   memory type, importance, tags, TTL/metadata and input limits.
2. **Typed classification and checks:** deterministic type handling when an LLM
   is absent or disabled; optional prompt-injection/security checks; duplicate
   and contradiction checks where enabled.
3. **Embedding and storage:** embed text with the configured embedder
   (`BAAI/bge-small-en-v1.5` default; MPS/CPU selected by configuration), write
   the memory payload and vector to Qdrant, and update SQLite/PostgreSQL
   metadata, lexical FTS5/BM25 indexes, graph links and durable mutation/outbox
   records inside coordinated write barriers.
4. **Lifecycle maintenance:** optional deduplication, consolidation triggers,
   retention/TTL bookkeeping and telemetry.

Batch ingestion uses `add_memories` with batched embedding, bulk lexical writes,
mutation snapshots and bounded batch reservations; failures are recorded for
idempotent retry/replay rather than silently dropped. Direct SQLite and Qdrant
writes require the same ownership/version checks as SDK writes.

## 3. Retrieval path

1. **Query planning:** normalize query text, detect temporal expressions,
   multi-hop/comparison intent, entity focus and graph/lexical expansion options
   within configured bounds.
2. **Candidate generation:** embed the query, search Qdrant collections with
   payload filters (user/tenant, type, session, metadata, validity time) and
   query the persistent SQLite FTS5/BM25 lexical index. Candidate depth, search
   workers and per-session/type limits are configurable.
3. **Fusion and ranking:** reciprocal rank fusion combines dense and lexical
   (and optional graph/span) signals; optional cross-encoder reranking
   (`cross-encoder/ms-marco-MiniLM-L-6-v2` default) applies batch, deadline and
   candidate limits. Exact-token or deadline bypasses are explicitly recorded.
4. **Assembly:** deduplicate and diversify evidence, expand excerpts within
   `RETRIEVAL_EXCERPT_MAX_CHARS`, attach provenance/breakdown and assemble
   context under configured token budgets. Oversized formatted output is
   rejected by hard budgets rather than silently truncated.
5. **Caching and feedback:** query results cache keys include cache generation
   and content versions so out-of-band text edits or restore/rollback cannot
   serve stale payloads; relevance feedback updates future scoring signals.

Loopback/local Qdrant and SQLite are the default embedded deployment; remote
Qdrant, PostgreSQL metadata and Redis cache/coordination are optional.

## 4. Memory lifecycle and truth maintenance

- **Typed memories:** fact, preference, goal, habit, event, conversation and
  context records with importance, confidence, access counters, metadata, tags,
  sessions and provenance/embeddings metadata.
- **Importance, decay and retention:** access-based tracking, configurable decay
  and TTL/expiration, archival/retention policies, soft deletion, tombstoned
  hard forget and user/tenant export/forget helpers. Retention jobs run through
  durable job infrastructure or explicit API calls.
- **Consolidation / sleep phase:** periodic or on-demand review promotes,
  merges, archives or synthesizes memories; dry-run and LLM-disabled fallbacks
  avoid silent loss. See [SLEEP_PHASE_ARCHITECTURE.md](SLEEP_PHASE_ARCHITECTURE.md)
  and [MEMORY_MANAGEMENT.md](MEMORY_MANAGEMENT.md).
- **Truth maintenance:** detects contradictions and supports explicit or
  temporal resolution/retraction; superseded records retain history while
  current queries respect retraction/deletion state.
- **Bi-temporal facts:** store facts with valid time and system time, revise
  or retract them and query as-of valid/system time with user isolation; see
  [bi_temporal.md](bi_temporal.md) and [MEMORY_PROVENANCE_GUIDE.md](MEMORY_PROVENANCE_GUIDE.md).
- **Identity and dedup:** stable memory identity, content/version digests,
  dedup clusters and merge suggestions are used to prevent duplicates and stale
  updates; deletion ledgers and write barriers prevent backup restore from
  resurrecting deleted records.

## 5. Sessions, graph and advanced surfaces

- **Sessions:** conversation/session records, summaries, session-scoped recall
  and session coverage metadata; see [SESSION_MANAGEMENT.md](SESSION_MANAGEMENT.md).
- **Knowledge graph:** entity/relationship extraction (pattern-based or
  optional LLM), graph persistence, graph-aware retrieval and dashboard graph
  visualization; see [FEATURES.md](FEATURES.md).
- **Context assembly:** token-budgeted context packs with provenance and hard
  formatted-output limits; see [context_assembly.md](context_assembly.md).
- **Multi-agent collaboration:** shared spaces, collaborators, permissions,
  notifications, conflicts/resolution and memory membership; see
  [MULTIAGENT_FEATURES.md](MULTIAGENT_FEATURES.md).
- **Prospective/procedural memory and triggers:** scheduled/event triggers,
  procedural rules/prompt templates and prospective intents, exposed through
  API/dashboard surfaces and disabled or opt-in according to configuration.

## 6. Consistency, durability and background jobs

- **Mutation consistency:** SQLite or PostgreSQL mutation logs/outbox with
  idempotency keys, optimistic versions and coordinated completion/failure;
  startup recovery replays incomplete operations. A control-store deletion
  ledger and backup/restore write barriers prevent deleted data resurrection;
  backup bundles include checksums and restore validation.
- **Jobs:** SQLite durable job store (single-owner in standalone) or PostgreSQL/
  Celery/RQ for distributed deployments; leases, fencing tokens, dead-letter
  handling and bounded pending queues avoid duplicate completion. Background
  manager/runs cover deduplication, consolidation, expiration, retention,
  reconciliation and cache maintenance.
- **Cache:** in-process local cache by default; optional Redis backend with
  generation-scoped keys and outage fallback; cache status is visible through
  observability endpoints.

## 7. Storage model

| Store | Contents | Notes |
| --- | --- | --- |
| Qdrant | Memory vectors and payloads; optional child-span vectors, payload indexes, write-lock collections | Authoritative for vector records; Qdrant snapshots are whole-collection and not tenant-scoped, so scrub exported artifacts on hard forget |
| SQLite (default) | Metadata/auth/accounts/audit, lexical FTS5 index, jobs, mutation outbox, control/deletion ledger | Single API worker in standalone; backup/restore and metadata migrations supported |
| PostgreSQL (distributed) | Same metadata/outbox/lifecycle/control surfaces with managed migrations; optional Postgres jobs | Required for multi-worker shared deployments |
| Redis (optional) | Shared cache/coordination and Celery broker/results | Requires Redis 7.2+; local cache fallback exists for cache-only use |
| Local files/SQLite | Graph persistence, model cache, optional control DB path | Disposable/validated backup paths documented in [BACKUP_RECOVERY.md](BACKUP_RECOVERY.md) |

Deployment profile validation (`python -m hippocampai.deployment --json profile`)
checks required infrastructure per profile. Migrations and backup/restore
drills are documented in [MIGRATIONS.md](MIGRATIONS.md) and
[BACKUP_RECOVERY.md](BACKUP_RECOVERY.md).

## 8. Security, observability and operations

- **Authentication/authorization:** API-key/user auth (opt-in `USER_AUTH_ENABLED`),
  owner/tenant authorization on routes and retrieval filters, granular admin
  guards, login/rate limiters, secret redaction and non-root container images;
  see [SECURITY.md](SECURITY.md) and [AUTHORIZATION_BASELINE.md](AUTHORIZATION_BASELINE.md).
- **Observability:** Prometheus metrics endpoints, optional OTLP trace/metrics
  export, structured JSON logs with redaction, request tracing/usage endpoints
  and dashboard observability views; see
  [MONITORING_INTEGRATION_GUIDE.md](MONITORING_INTEGRATION_GUIDE.md) and
  [TELEMETRY.md](TELEMETRY.md).
- **Deployment topology:** embedded SDK, standalone API (SQLite/local cache,
  one worker), isolated distributed staging `compose.core.yml` (PostgreSQL +
  Redis + Qdrant on loopback) and full `docker-compose.yml` with frontend,
  Celery/Flower, Prometheus and Grafana; see [DEPLOYMENT.md](DEPLOYMENT.md).
- **Known trade-offs:** cross-encoder reranking adds latency; 1M/10M scale tiers
  are not locally certified; official QA/competitor benchmarks are blocked in
  the published environment; details and failures are disclosed in
  [Benchmarks](benchmarks.md) and [METHODOLOGY](benchmarks/METHODOLOGY.md).
