# HippocampAI Documentation

Canonical documentation index. Current verified status and known gaps are tracked
in [GAP_REGISTER.md](GAP_REGISTER.md) and [ENGINEERING_PROGRESS.md](ENGINEERING_PROGRESS.md).
Historical phase reports are archived under [archive/](archive/README.md) and are
not current status claims.

## Getting started

- [Quickstart](QUICKSTART.md) — verified SDK, REST API, remote client, Docker and MCP quickstarts
- [Getting started](GETTING_STARTED.md) — setup, providers, deployment and examples
- [Simple API](QUICK_START_SIMPLE.md) — `SimpleMemory` / `SimpleSession` compatibility API
- [Chat demo](CHAT_DEMO_GUIDE.md) — interactive chatbot memory demo
- [Troubleshooting](TROUBLESHOOTING.md)

## Core concepts

- [Architecture](ARCHITECTURE.md) — components, storage, retrieval, consistency
- [Features](FEATURES.md) — retrieval, lifecycle, graph, temporal and intelligence capabilities
- [Memory management](MEMORY_MANAGEMENT.md) — quality, health, dedup and consolidation
- [Bi-temporal facts](bi_temporal.md) and [context assembly](context_assembly.md)
- [Custom schema](custom_schema.md), [sessions](SESSION_MANAGEMENT.md), [multi-agent](MULTIAGENT_FEATURES.md)
- [Memory conflict resolution](MEMORY_CONFLICT_RESOLUTION_GUIDE.md)
- [Advanced compression](ADVANCED_COMPRESSION_GUIDE.md) and [auto-summarization](AUTO_SUMMARIZATION_GUIDE.md)
- [Versioning and retention](VERSIONING_AND_RETENTION_GUIDE.md)

## SDK and API reference

- [Python API reference](API_REFERENCE.md)
- [Library complete reference](LIBRARY_COMPLETE_REFERENCE.md)
- [REST / SaaS API reference](SAAS_API_COMPLETE_REFERENCE.md)
- [User guide](USER_GUIDE.md) and [SaaS guide](SAAS_GUIDE.md)
- [Providers](PROVIDERS.md) and [provider tracing](provider_tracing.md)
- [MCP server](MCP_SERVER.md)
- [Cross-interface parity matrix](API_PARITY.md)
- [Telemetry](TELEMETRY.md)

## Integrations

- [Integrations](INTEGRATIONS.md) — framework adapters and examples
- [Examples](../examples/README.md)
- [API reference](API_REFERENCE.md) for async/unified client usage

## Architecture

- [Architecture overview](ARCHITECTURE.md)
- [Sleep phase / consolidation](SLEEP_PHASE_ARCHITECTURE.md)
- [Qdrant write path](QDRANT_WRITE_PATH.md)
- [Architecture decision records](ADR/)

## Deployment

- [Deployment guide](DEPLOYMENT.md) — embedded, standalone, Compose, distributed, frontend
- [Configuration reference](CONFIGURATION.md) (generated from `Config` schema)
- [Core stack and release notes](CORE_STACK_AND_RELEASE.md)
- [Migrations](MIGRATIONS.md) and [backup/recovery](BACKUP_RECOVERY.md)
- [Release checklist](RELEASE_CHECKLIST.md)
- [Production baseline](PRODUCTION_BASELINE.md)
- [UI guide](UI_GUIDE.md)

## Security and operations

- [Security](SECURITY.md) and [authorization baseline](AUTHORIZATION_BASELINE.md)
- [Operations, observability and alerts](MONITORING_INTEGRATION_GUIDE.md)
- [Telemetry and OTLP export](TELEMETRY.md)
- [Resilience](RESILIENCE.md) and [Qdrant write path](QDRANT_WRITE_PATH.md)
- [Backup and recovery](BACKUP_RECOVERY.md)
- [Dependency audit](DEPENDENCY_AUDIT.md) and [CI documentation](CI.md)

## Benchmarks

- [Benchmark index and latest results](benchmarks.md)
- [Phase 86 final certification artifacts](benchmarks/phase86-certification/README.md)
- [Phase 86 final certification report](PHASE86_FINAL_CERTIFICATION.md)
- [Phase 62–70 certification artifacts](benchmarks/phase62-70-certification/README.md)
- [Phase 62–70 dashboard](benchmarks/phase62-70-certification/dashboard/dashboard.md)
- [Phase 66 protocol verification](PHASE66_BENCHMARK_PROTOCOLS.md)
- [Phase 67 competitor readiness](PHASE67_COMPETITOR_READINESS.md)
- [Phase 68 scale/concurrency profile](PHASE68_SCALE_CONCURRENCY.md)
- [Phase 69 reliability evidence](PHASE69_RELIABILITY.md)
- [Phase 76 retrieval optimization](PHASE76_RETRIEVAL_OPTIMIZATION.md)
- [Phase 77 benchmark certification and targets](PHASE77_BENCHMARKS.md)
- [Phase 78 competitor evaluation readiness](PHASE78_COMPETITOR_EVALUATION.md)
- [Phase 79 production readiness](PHASE79_PRODUCTION_READINESS.md)
- [Evaluation harness](EVALUATION.md)

## Engineering history and status

- [Gap register](GAP_REGISTER.md)
- [Engineering progress](ENGINEERING_PROGRESS.md)
- [Phase 61–70 production checklist](PHASE61_70_PRODUCTION_CHECKLIST.md)
- [Phase 71–80 production checklist](PHASE71_80_PRODUCTION_CHECKLIST.md)
- [Phase 86 final recertification narrative](PHASE86_FINAL_CERTIFICATION.md)
- [Phase 85 testing and certification evidence](PHASE85_TESTING_CERTIFICATION.md)
- [Phase 87 data integrity and disaster recovery](PHASE87_DATA_INTEGRITY_DR.md)
- [Phase 88 retrieval latency optimization](PHASE88_LATENCY_OPTIMIZATION.md)
- [Phase 89 multi-hop retrieval](PHASE89_MULTIHOP_RETRIEVAL.md)
- [Phase 90 ingestion and indexing](PHASE90_INGESTION_INDEXING.md)
- [Phase 91 reliability, coverage and load](PHASE91_RELIABILITY_CERTIFICATION.md)
- [Phase 92 benchmark evaluation and publication](PHASE92_BENCHMARK_EVALUATION.md)
- [Phase 93 final certification](PHASE93_FINAL_CERTIFICATION.md)
- [Phase 94 data integrity, backup barriers and deletion ledger](PHASE94_DATA_INTEGRITY.md)
- [Phase 95 cache and context correctness](PHASE95_CACHE_CONTEXT.md)
- [Phase 96 retrieval and ingestion performance](PHASE96_RETRIEVAL_PERFORMANCE.md)
- [Phase 97 external load generators and scale tiers](PHASE97_LOAD_TESTING.md)
- [Phase 98 coverage additions and retrieval quality diagnosis](PHASE98_COVERAGE_RETRIEVAL.md)
- [Phase 62–70 certification narrative](PHASE62_70_CERTIFICATION.md)
- [Master implementation checklist](MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md)
- [Historical phase reports archive](archive/README.md)
- [Changelog](../CHANGELOG.md) and [contributing](CONTRIBUTING.md)

## Verification

- [Testing guide](TESTING_GUIDE.md)
- [CI documentation](CI.md)
- Historical [deployment readiness snapshot](archive/DEPLOYMENT_READINESS_REPORT.md) — superseded
