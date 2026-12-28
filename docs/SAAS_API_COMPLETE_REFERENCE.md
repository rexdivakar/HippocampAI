# SaaS REST API Reference

The API is served by the FastAPI application
(`hippocampai.api.async_app:app`). Interactive OpenAPI documentation is available
at `/docs` and raw schema at `/openapi.json` on a running server. Canonical
memory endpoints support both colon-style compatibility routes and RESTful
routes; all request bodies use JSON.

## Authentication, ownership and limits

- When `USER_AUTH_ENABLED=true`, every request must authenticate with a user
  session/API key or admin session according to the route's scope. SDK/API-key
  clients send `Authorization: Bearer <api_key>` (or `HIPPOCAMPAI_API_KEY`).
- `X-User-Auth: false` is accepted only when the server runs in local/disabled-auth
  mode (`USER_AUTH_ENABLED=false`).
- Tenant-scoped routes bind the owner from the authenticated principal; passing
  a different `user_id` in the body is rejected or overridden by ownership
  checks. Admin-only routes require an admin session.
- Request bodies are limited by `MAX_REQUEST_BODY_BYTES` (default 10 MB); batch
  size and search `k` are bounded by `API_MAX_BATCH_ITEMS` / `API_MAX_SEARCH_K`.
- Optional `X-Request-ID` propagates correlation IDs; responses include
  `X-Request-ID`. Memory writes accept `Idempotency-Key` (where applicable) and
  updates accept `If-Match`/ETag-style optimistic versions.

## Health and metrics

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz`, `/health` | Liveness check |
| `GET` | `/metrics` | Prometheus text exposition (501 if `prometheus-client` is absent) |
| `GET` | `/stats` | Cache/store statistics for the service |
| `GET` | `/api/diagnostics/capabilities` | Admin-safe capability matrix (no secrets/paths) |

## Memory operations

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/memories` | Create one memory (canonical REST route) |
| `POST` | `/v1/memories:remember` | Create one memory (colon compatibility alias) |
| `POST` | `/v1/memories/query` | Query/recall memories |
| `POST` | `/v1/memories:recall` | Recall by semantic query (alias) |
| `POST` | `/v1/memories/extract` | Extract multiple memories from conversation text |
| `POST` | `/v1/memories:extract` | Extract alias |
| `POST` | `/v1/memories:get` | List memories with filters |
| `GET` | `/v1/memories/{memory_id}` | Fetch a memory by ID (404 if absent) |
| `PATCH` | `/v1/memories/{memory_id}` | Update text, importance, tags, metadata, TTL |
| `PATCH` | `/v1/memories:update` | Update alias |
| `DELETE` | `/v1/memories/{memory_id}` | Delete one memory (staged tombstone workflow) |
| `DELETE` | `/v1/memories:delete` | Delete alias |
| `POST` | `/v1/memories/expire` | Delete/expire memories past TTL |
| `POST` | `/v1/memories/cleanup` | Global cleanup alias (admin/back-compat guarded) |
| `GET` | `/v1/memories/analytics` | Memory analytics for the current user |
| `POST` | `/v1/memories/deduplicate` | Deduplicate user memories (`dry_run` supported) |
| `POST` | `/v1/memories/consolidate` | Consolidate similar memories (`dry_run` supported) |

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/memories:remember \
  -H 'Content-Type: application/json' \
  -d '{"text":"Alice prefers oat milk","user_id":"alice","type":"preference"}'

curl -s -X POST http://127.0.0.1:8000/v1/memories:recall \
  -H 'Content-Type: application/json' \
  -d '{"query":"coffee preference","user_id":"alice","k":5}'
```

### Batch operations

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/memories/batch` | Batch create with per-item result accounting |
| `POST` | `/v1/memories/batch/get` | Fetch many memories by IDs |
| `DELETE` | `/v1/memories/batch` | Batch delete |
| `PATCH` | `/v1/memories/batch` | Batch update |
| `POST` | `/v1/memories/batch/delete` | Legacy batch-delete alias |

## Background jobs, consistency and observability

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/v1/background/status` | Worker/queue status |
| `GET` | `/v1/background/jobs` | List durable jobs (admin) |
| `GET` | `/v1/background/jobs/dead-letter` | List dead-letter jobs (admin) |
| `POST` | `/v1/background/jobs/{job_id}/dead-letter` | Move job to dead-letter (admin) |
| `POST` | `/v1/background/jobs/{job_id}/requeue` | Requeue dead-letter job (admin) |
| `POST` | `/v1/background/dedup/trigger` | Trigger deduplication task |
| `POST` | `/v1/background/consolidate/trigger` | Trigger consolidation task |
| `GET` | `/api/consistency/status` | Mutation/outbox/tombstone status |
| `GET` | `/api/consistency/operations` | List mutation operations |
| `GET` | `/api/consistency/tombstones` | List tombstones |
| `POST` | `/api/consistency/reconcile` | Reconcile pending operations/orphans |
| `POST` | `/api/consistency/snapshots/purge` | Purge Qdrant snapshots (admin) |
| `GET` | `/api/observability/overview` | Tenant-scoped safe runtime/metrics overview |
| `POST` | `/v1/observability/explain` | Explain retrieval scores |
| `POST` | `/v1/observability/visualize` | Similarity visualization data |
| `POST` | `/v1/observability/heatmap` | Similarity heatmap |
| `POST` | `/v1/observability/profile` | Query/retrieval profile |

## Sessions, feedback and lifecycle

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/sessions/list` | List sessions |
| `GET` | `/api/sessions/{session_id}` | Get session details |
| `GET` | `/api/sessions/stats` | Session stats (admin) |
| `POST` | `/api/sessions/soft-delete` | Soft-delete sessions (admin) |
| `POST` | `/api/sessions/wipe-user-data` | Wipe user sessions (admin) |
| `POST` | `/api/sessions/restore` | Restore deleted session (admin) |
| `POST` | `/v1/memories/{memory_id}/feedback` | Submit relevance feedback |
| `GET` | `/v1/memories/{memory_id}/feedback` | Feedback for a memory |
| `GET` | `/v1/feedback/stats` | Feedback aggregates |
| `POST` | `/api/lifecycle/memories/{memory_id}/quarantine` | Quarantine memory |
| `POST` | `/api/lifecycle/memories/{memory_id}/release` | Release quarantine |
| `POST` | `/api/lifecycle/tms/beliefs/evaluate` | Evaluate/update TMS belief |
| `GET` | `/api/lifecycle/tms/beliefs/{memory_id}` | Get belief state |
| `POST` | `/api/lifecycle/tms/beliefs/{belief_id}/revise` | Append belief revision |
| `GET` | `/api/lifecycle/tms/beliefs/{belief_id}/history` | Revision history |
| `GET` | `/api/lifecycle/tms/contradictions` | List contradiction links |
| `POST` | `/api/lifecycle/tms/contradictions/{link_id}/resolve` | Resolve contradiction |
| `GET`/`POST` | `/api/lifecycle/retention/policies` | List/create retention policies |
| `GET`/`PATCH`/`DELETE` | `/api/lifecycle/retention/policies/{policy_id}` | Manage policy |
| `POST` | `/api/lifecycle/retention/apply` | Apply retention policy |
| `GET` | `/api/lifecycle/retention/stats` | Retention statistics (admin) |

## Temporal, context, triggers and memory features

| Group | Endpoints |
| --- | --- |
| Bi-temporal facts | `POST /v1/bitemporal/facts:store`, `:revise`, `:retract`, `:query`, `:history`, `:latest` |
| Context assembly | `POST /v1/context:assemble`, `POST /v1/context:assemble/text` |
| Sessions/conversation summaries | `/api/sessions/*` |
| Intelligence | `/v1/intelligence/facts:extract`, `/v1/intelligence/entities:extract`, `/v1/intelligence/relationships:analyze`, `/v1/intelligence/clustering:analyze`, `/v1/intelligence/temporal:analyze` |
| Memory analysis | `/v1/temporal/*`, `/v1/conflicts/*`, `/v1/health/*`, `/v1/provenance/*`, `/v1/monitoring/*`, `/v1/lifecycle/*` |
| Triggers | `POST/GET /v1/triggers`, `DELETE /v1/triggers/{trigger_id}`, `GET /v1/triggers/{trigger_id}/history` |
| Procedural memory | `/v1/procedural/rules`, `/v1/procedural/extract`, `/v1/procedural/inject`, `/v1/procedural/consolidate`, `/v1/procedural/rules/{rule_id}/quarantine|release` |
| Prospective memory | `/v1/prospective/intents`, `:parse`, `:evaluate`, `:consolidate`, `:expire` |
| Consolidation | `/api/consolidation/status|runs|stats|trigger|config|latest` |
| Compaction | `/api/compaction/compact|preview|types|history` |
| Corrections/healing | `/v1/healing/health`, `/cleanup`, `/deduplication`, `/consolidate`, `/config` |
| Predictions | `/v1/predictions/patterns|anomalies|recommendations|forecast|insights|activity/peaks|trends` |
| Embedding migration | `/api/migration/migrate`, `/migration/{id}|cutover|rollback|cancel` |

## Administration, auth, audit and usage

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/admin/login` | Admin session login |
| `POST` | `/admin/logout` | Admin logout |
| `GET`/`POST` | `/admin/users` | List/create users (admin) |
| `GET`/`PATCH`/`DELETE` | `/admin/users/{user_id}` | Manage user (admin) |
| `GET`/`POST`/`DELETE` | `/admin/api-keys/*` | List/create/revoke API keys (admin) |
| `GET` | `/admin/health` | Admin health |
| `POST` | `/auth/signup`, `/auth/validate` | User signup/session validation |
| `GET` | `/auth/session/{user_id}/exists` | Session existence |
| `GET`/`POST` | `/api/audit/logs`, `/api/audit/logs/search` | Audit logs/search (admin) |
| `GET` | `/api/audit/stats`, `/actions`, `/severities` | Audit metadata |
| `GET`/`POST` | `/api/audit/retention/policy`, `/cleanup` | Audit retention |
| `GET` | `/api/usage/me`, `/platform`, `/quotas` | Usage/quotas for user/admin |
| `GET` | `/api/dashboard/stats` | Tenant-scoped dashboard stats |
| `GET`/`POST` | `/api/v1/tasks/*` | Celery task submission/status (when mounted) |
| `/api/collaboration/*` | Collaboration spaces, members, conflicts (admin/owner scoped) |

Exact request/response models are generated in the live OpenAPI schema at
`/openapi.json`; see [USER_GUIDE.md](USER_GUIDE.md) and
[DEPLOYMENT.md](DEPLOYMENT.md) for startup, authentication, and deployment
profiles. Curl examples in this reference use a local server started with
`USER_AUTH_ENABLED=false`; enable authentication for any shared deployment.
