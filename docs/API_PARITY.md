# Cross-interface API parity

Canonical current scope for SDK (`MemoryClient` / `AsyncMemoryClient`), REST
(`hippocampai.api.async_app`) and local MCP (`hippocampai-mcp`).

## Core memory operations

| Operation | SDK | REST | MCP | Notes |
| --- | --- | --- | --- | --- |
| Store/remember | `MemoryClient.remember` / `async_remember` | `POST /v1/remember`, `POST /v1/memories` | `remember` | MCP fixes the configured user; REST/SDK accept explicit user ids with auth scoping. |
| Semantic/hybrid recall | `recall` / `async_recall` | `POST /v1/recall`, `POST /v1/memories/query` | `recall` | MCP separates prospective reminders from stored memories and enforces query size budgets. |
| List/filter memories | `get_memories` | `GET /v1/memories`, `POST /v1/memories/get` | `get_memories` | MCP lists only the configured user; tags/type filters supported. |
| Get one memory | `get_memory` | `GET /v1/memories/{id}`, legacy `POST /v1/memories/{id}` | `get_memory` | MCP returns indistinguishable not-found errors for foreign/missing ids. |
| Update memory | `update_memory` | `PATCH /v1/memories/{id}`, legacy `PATCH /v1/memories/{id}` | `update_memory` | MCP checks ownership and holds the per-user Qdrant write lock. |
| Delete memory | `delete_memory` | `DELETE /v1/memories/{id}`, batch routes | `delete_memory` | MCP deletes only owned memories and reports already-deleted state honestly. |
| Context assembly | yes | `POST /v1/context:assemble`, `POST /v1/context/:assemble/text` | `assemble_context` | Read-only MCP context assembly enforces a hard token budget and is scoped to the configured user. |
| Batch operations | yes | `/v1/memories/batch*`, `/v1/memories/get` | no | Model-facing MCP surface stays single-operation and bounded. |
| Context/feedback/retention/lifecycle/admin | yes | feature routers + admin routes | no | Operational and multi-step workflows are REST/SDK features. Durable job admin endpoints (`/v1/background/jobs*`) are admin-only REST routes; MCP stdio is a single-user memory interface without admin credentials. |

## Shared contract expectations

- Memory ids are validated where ownership is enforced (MCP and foreign-id
  checks); tenant isolation is covered by REST route tests and SDK client tests.
- Error responses never disguise storage failures as missing memories. REST uses
  the top-level error envelope (`detail`, `error`, `message`, `request_id`);
  MCP returns `ToolError` text without leaking host/secret details.
- Query and text size budgets come from shared config fields (`QUERY_MAX_CHARS`,
  `QUERY_MAX_TOKENS`, `MAX_MEMORY_TEXT_CHARS`).
- Background job recovery/coordination/backpressure applies to durable job queues
  (SQLite/PostgreSQL) and is exposed through REST admin endpoints plus status
  endpoints; SDK/REST/MCP parity is tested for the core CRUD surface in
  `tests/test_phase79_production_readiness.py` and existing contract tests.

## Explicitly out of scope for MCP parity

MCP does not expose tenant admin, billing, job-dead-letter administration,
arbitrary background triggers or batch endpoints. Those remain REST/SDK
interfaces because the local stdio MCP server serves one configured user and has
no API admin identity. Remote MCP transports still require bearer auth and
tool allowlists/read-only mode.
