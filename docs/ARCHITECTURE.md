# Architecture Overview

HippocampAI is a persistent memory engine for AI agents and applications. Apps
and agents reach a single memory engine through a Python SDK, FastAPI REST API
or MCP server; the engine combines hybrid retrieval, memory lifecycle and truth
maintenance, temporal facts, and session/graph context over Qdrant vectors and
SQLite or PostgreSQL state. Optional LLM providers, Redis cache/coordination and
observability exporters are secondary.

For the full component design see [Detailed architecture](ARCHITECTURE_DETAILED.md).

## High-level flow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture/overview-dark.svg">
  <img src="assets/architecture/overview-light.svg" alt="HippocampAI architecture: apps and agents connect through the Python SDK, REST API or MCP server to the memory engine, which uses hybrid retrieval, lifecycle/truth-maintenance, temporal and session/graph subsystems backed by Qdrant and SQLite or PostgreSQL; optional LLM, Redis and observability services are secondary." width="560">
</picture>

The same flow as editable Mermaid:

```mermaid
flowchart TB
    Apps["Apps, agents and MCP hosts"] --> Interfaces["Python SDK · REST API · MCP server"]
    Interfaces --> Engine["HippocampAI memory engine"]
    Engine --> Retrieval["Hybrid retrieval<br/>vectors + FTS5/BM25 + RRF + rerank"]
    Engine --> Lifecycle["Lifecycle & truth maintenance"]
    Engine --> Temporal["Temporal facts"]
    Engine --> Sessions["Sessions & graph context"]
    Retrieval --> Qdrant[("Qdrant vectors")]
    Lifecycle --> Stores[("SQLite or PostgreSQL<br/>metadata · lexical · jobs · outbox")]
    Temporal --> Stores
    Sessions --> Stores
    Engine -. optional .-> Side["LLM provider · Redis cache · Prometheus/OTLP"]
```

## Layers

1. **Interfaces:** synchronous `MemoryClient`, async `AsyncMemoryClient`,
   `UnifiedMemoryClient` / remote clients, FastAPI REST routes under `/v1` and
   `/api`, MCP stdio/remote tools, framework adapters and the React dashboard.
2. **Memory engine:** request routing, identity/dedup, typed memory writes,
   hybrid retrieval and fusion, reranking, context assembly, consistency
   coordination, lifecycle/retention, truth maintenance and feedback.
3. **Subsystems:** hybrid retrieval (Qdrant vectors, SQLite FTS5/BM25, RRF,
   rerankers and query planning), lifecycle/TMS, bi-temporal facts, sessions,
   graph/context and collaboration/prospective/procedural memory surfaces.
4. **Stores:** Qdrant is authoritative for memory records, vectors and payloads;
   SQLite (default local/dedicated) or PostgreSQL (distributed) holds metadata,
   lexical state, auth/accounts/audit, jobs, mutation outbox and control stores.
5. **Optional services:** an LLM provider (Ollama or hosted, disabled with
   `LLM_PROVIDER=none`), Redis shared cache/coordination (local in-process cache
   is the default) and Prometheus/OTLP observability.

## Key invariants

- **Typed, user-scoped memory:** records carry user/tenant ownership, type,
  importance, tags, timestamps and optional session/agent scope; retrieval and
  mutation enforce ownership boundaries.
- **Hybrid retrieval with persistence:** dense vectors and lexical BM25/FTS5
  are fused with reciprocal rank fusion and optional cross-encoder reranking;
  query plans, temporal matching and bounded multi-hop expansion stay bounded
  by configured candidate and token budgets.
- **Truth maintenance and temporal history:** contradictions can be detected and
  retracted, bi-temporal facts retain valid/system time, and deletion/forget
  workflows write durable tombstones/ledgers so backups cannot resurrect data.
- **Durability and consistency:** mutations are coordinated through durable
  outbox/replay, optimistic versions and idempotency keys; background jobs use
  leases/fencing/dead-letter handling. Embedded and standalone profiles use
  SQLite with a single API worker; distributed profiles use PostgreSQL plus
  Redis/Celery/RQ.
- **Observability without secrets:** structured logs redact credentials and
  sensitive fields; optional Prometheus/OTLP metrics cover retrieval, cache,
  jobs, consistency and provider health.

## Storage and deployment profiles

| Profile | Metadata / jobs | Vectors | Cache | Typical use |
| --- | --- | --- | --- | --- |
| Embedded SDK | SQLite + local job store | Qdrant | In-process local cache | Local development, single-process agents |
| Standalone API | SQLite + local job store (single worker) | Qdrant | In-process local cache | Single-node private API deployment |
| Distributed | PostgreSQL + PostgreSQL/Celery/RQ jobs | Qdrant | Redis | Multi-worker/shared deployments (`compose.core.yml`, `docker-compose.yml`) |

See [Configuration](CONFIGURATION.md), [Deployment](DEPLOYMENT.md),
[Qdrant write path](QDRANT_WRITE_PATH.md) and
[Detailed architecture](ARCHITECTURE_DETAILED.md).
