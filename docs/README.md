# HippocampAI Documentation

Canonical documentation index for HippocampAI users, operators and contributors.
Start with [Getting Started](#getting-started), then pick the guide for your
interface or deployment. Current benchmark status and known limitations live in
[Benchmarks](#benchmarks); historical implementation reports are preserved
separately behind the [Engineering history](#engineering-history) index and are
not current status claims.

## Getting Started

- [Quickstart](QUICKSTART.md) — executable local SDK, pinned Qdrant, LLM-free operation, REST, MCP and Compose notes
- [Getting started](GETTING_STARTED.md) — setup, providers, deployment and examples
- [Simple API](QUICK_START_SIMPLE.md) — `SimpleMemory` / `SimpleSession` compatibility API
- [User guide](USER_GUIDE.md) and [unified client guide](UNIFIED_GUIDE.md)
- [Chat demo](CHAT_DEMO_GUIDE.md) — interactive chatbot memory demo
- [Troubleshooting](TROUBLESHOOTING.md) — common setup and runtime issues

## Memory Concepts

- [Features](FEATURES.md) — retrieval, lifecycle, graph, temporal and intelligence capabilities
- [Memory management](MEMORY_MANAGEMENT.md) — quality, health, dedup and consolidation
- [Memory management API](MEMORY_MANAGEMENT_API.md) and [memory provenance](MEMORY_PROVENANCE_GUIDE.md)
- [Memory conflict resolution](MEMORY_CONFLICT_RESOLUTION_GUIDE.md)
- [Bi-temporal facts](bi_temporal.md) and [context assembly](context_assembly.md)
- [Sessions](SESSION_MANAGEMENT.md), [multi-agent collaboration](MULTIAGENT_FEATURES.md) and [custom schema](custom_schema.md)
- [Sleep phase / consolidation architecture](SLEEP_PHASE_ARCHITECTURE.md)
- [Advanced compression](ADVANCED_COMPRESSION_GUIDE.md), [auto-summarization](AUTO_SUMMARIZATION_GUIDE.md) and [versioning/retention](VERSIONING_AND_RETENTION_GUIDE.md)
- [New features guide](NEW_FEATURES_GUIDE.md) and [feature catalog](NEW_FEATURES.md)

## Python SDK

- [Python API reference](API_REFERENCE.md)
- [Complete library reference](LIBRARY_COMPLETE_REFERENCE.md)
- [Providers](PROVIDERS.md) and [provider tracing](provider_tracing.md)
- [Cross-interface parity matrix](API_PARITY.md)

## REST API

- [REST / SaaS API reference](SAAS_API_COMPLETE_REFERENCE.md)
- [SaaS guide](SAAS_GUIDE.md)
- [API parity matrix](API_PARITY.md)
- [Providers](PROVIDERS.md)
- [Telemetry and OTLP export](TELEMETRY.md)

## MCP

- [MCP server](MCP_SERVER.md) — stdio and remote MCP transport, tools and auth
- [API parity matrix](API_PARITY.md) — MCP vs SDK/REST surface

## Framework Integrations

- [Integrations](INTEGRATIONS.md) — LangChain/LangGraph, LlamaIndex, CrewAI, AutoGen, PydanticAI and adapters
- [Examples](../examples/README.md)
- [Memory management API](MEMORY_MANAGEMENT_API.md)

## Architecture

- [Architecture overview](ARCHITECTURE.md) — concise component and data-flow overview
- [Detailed architecture](ARCHITECTURE_DETAILED.md) — retrieval, lifecycle, storage, durability, security and observability
- [Qdrant write path](QDRANT_WRITE_PATH.md)
- [Sleep phase architecture](SLEEP_PHASE_ARCHITECTURE.md)
- [Architecture decision records](ADR/README.md)

## Configuration

- [Configuration reference](CONFIGURATION.md) — generated from `Config` and platform schemas
- [Providers](PROVIDERS.md) — Ollama, hosted providers and OpenAI-compatible presets
- [Provider tracing](provider_tracing.md)
- [Package structure](PACKAGE_STRUCTURE.md)

## Deployment

- [Deployment guide](DEPLOYMENT.md) — embedded, standalone SQLite, isolated distributed Compose, distributed and frontend profiles
- [Core stack and release notes](CORE_STACK_AND_RELEASE.md)
- [Migrations](MIGRATIONS.md) and [backup/recovery](BACKUP_RECOVERY.md)
- [Resilience and failure modes](RESILIENCE.md)
- [Production baseline](PRODUCTION_BASELINE.md)
- [UI guide](UI_GUIDE.md) — React dashboard pages, screenshots and operations
- [Performance tuning](PERFORMANCE.md)

## Security

- [Security guide](SECURITY.md) — authentication, tenant isolation, secrets, limits and deployment hardening
- [Authorization baseline](AUTHORIZATION_BASELINE.md)
- [Dependency audit](DEPENDENCY_AUDIT.md)

## Observability

- [Monitoring, observability and alerts](MONITORING_INTEGRATION_GUIDE.md)
- [Telemetry and OTLP export](TELEMETRY.md)
- [Resilience and failure modes](RESILIENCE.md)
- [Performance tuning](PERFORMANCE.md)

## Benchmarks

- [Benchmark publication and latest results](benchmarks.md) — Categories A–E, charts, CSV tables, gate outcomes and blockers
- [Benchmark methodology and provenance](benchmarks/METHODOLOGY.md) — dataset pins, protocols, adaptations, standalone commits and status
- [Full-dataset retrieval artifacts](benchmarks/full-dataset-eval/README.md)
- [Standalone performance artifacts](benchmarks/standalone-performance/README.md)
- [Load and scale tier artifacts](benchmarks/load-scale/README.md)
- [Evaluation harness guide](EVALUATION.md)

## Contributing

- [Contributing guide](CONTRIBUTING.md)
- [Testing guide](TESTING_GUIDE.md)
- [CI and release validation](CI.md)
- [Changelog](../CHANGELOG.md)

## Engineering history

- [Engineering history index](ENGINEERING_HISTORY.md) — archived phase reports, historical benchmark campaigns, superseded snapshots and compatibility redirects
- [Documentation archive](archive/README.md)
