# HippocampAI

![HippocampAI — Persistent Memory for Intelligent AI Agents](docs/assets/brand/banner.svg)

**Self-hosted persistent memory for AI agents and applications.** Hybrid
retrieval, typed memory, truth maintenance, temporal facts and durable storage
behind a Python SDK, REST API, MCP server and React dashboard.

[![PyPI version](https://badge.fury.io/py/hippocampai.svg)](https://pypi.org/project/hippocampai/)
[![Python versions](https://img.shields.io/pypi/pyversions/hippocampai.svg)](https://pypi.org/project/hippocampai/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/rexdivakar/HippocampAI/ci.yml?branch=main&label=CI)](https://github.com/rexdivakar/HippocampAI/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-index-brightgreen.svg)](docs/README.md)
[![Downloads](https://pepy.tech/badge/hippocampai)](https://pepy.tech/project/hippocampai)

## Benchmark highlights

**Full-dataset retrieval evaluation** at clean commit `08cf295` (HippocampAI
0.6.1, Apple M2 Pro 16 GB, Qdrant 1.20.4, `LLM_PROVIDER=none`, retrieval-only
adapted protocol, no QA judge). LongMemEval-S, LoCoMo and BEIR SciFact/NFCorpus
gate outcomes are **17 PASS / 13 FAIL**; unmet targets remain visible.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/retrieval-quality-dark.svg">
  <img src="docs/assets/charts/retrieval-quality-light.svg" alt="Grouped zero-based bars of Recall@5, Recall@10 and Recall@20 for HippocampAI native engine and BM25 sparse control across LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus." width="720">
</picture>

<!-- BENCHMARK_HIGHLIGHTS_TABLE_START -->
| Dataset | Engine | Recall@5 | Recall@20 | P95 latency (ms) | Ingestion (records/s) |
| --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | 0.9533 | 0.9935 | 153.0 | 79.6 |
| LongMemEval-S | BM25 sparse control | 0.9180 | 0.9809 | 9.2 | 5551.5 |
| LoCoMo | HippocampAI native engine | 0.6178 | 0.6920 | 48.1 | 259.6 |
| LoCoMo | BM25 sparse control | 0.4853 | 0.6358 | 5.3 | 211387.9 |
<!-- BENCHMARK_HIGHLIGHTS_TABLE_END -->

Artifacts record commit/version, dataset checksums, timestamp, hardware/OS,
models, DB versions, retrieval config, token budgets, protocol, counts, failures,
repeated runs and 95% CIs. Official QA, LongMemEval-M, competitors and 1M/10M
tiers are **BLOCKED**; 1K/10K and synthetic 100K read-scale tiers are separate.
Details: [Benchmarks](docs/benchmarks.md) · [Methodology](docs/benchmarks/METHODOLOGY.md).

## Quickstart

**Prerequisites:** Python 3.11+ and local Qdrant; no LLM, Redis or PostgreSQL is
required for local SDK use.

```bash
pip install hippocampai
docker run -d --name hippocampai-qdrant \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  qdrant/qdrant:v1.20.4@sha256:82ffd84c4e2fff9634e7d2ef1e48c17f397585e0f96e6d90362b95c89d8e6439
export LLM_PROVIDER=none
```

```python
from hippocampai import MemoryClient

# Reads Qdrant URL and settings from the environment; explicit override below.
client = MemoryClient(qdrant_url="http://127.0.0.1:6333")
memory = client.remember(
    "Alice prefers oat milk and works remotely on Tuesdays",
    user_id="alice",
    type="preference",
)
results = client.recall(
    "Where does Alice work and what does she drink?",
    user_id="alice",
    k=5,
)
if results:
    top = results[0]
    print(f"Found {len(results)} memories; top score {top.score:.3f}: {top.memory.text}")
else:
    print("No memories found")
```

**First-run downloads:** the embedding (`BAAI/bge-small-en-v1.5`) and reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) models are downloaded from Hugging Face
on first use unless cached. `LLM_PROVIDER=none` disables LLM calls but not these
downloads; set `ENABLE_RERANKING=false` or override `EMBED_MODEL`/`RERANKER_MODEL`.
See [Quickstart](docs/QUICKSTART.md) and [Troubleshooting](docs/TROUBLESHOOTING.md).

## Core capabilities

- **Hybrid retrieval:** dense vectors + SQLite FTS5/BM25, RRF fusion, cross-encoder reranking, query planning, bounded multi-hop/temporal matching and token-budgeted context.
- **Typed memory & lifecycle:** facts, preferences, goals, habits, events and context with importance/decay, dedup, TTL/retention and consolidation.
- **Truth maintenance & history:** contradiction detection/retraction, bi-temporal facts, tenant isolation and tombstoned hard-forget workflows.
- **Durable consistency:** outbox/replay, versions, idempotency, job leases/fencing, backup/restore validation and optional PostgreSQL/Redis.
- **Sessions, graph & context:** sessions, graph links, collaboration, prospective/procedural memory, feedback and token-budgeted context packs.
- **Platform interfaces:** sync/async SDK, FastAPI REST API with auth/rate limits, MCP server, framework adapters and React dashboard with metrics/OTLP.

## Architecture overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture/overview-dark.svg">
  <img src="docs/assets/architecture/overview-light.svg" alt="HippocampAI architecture: apps and agents connect through the Python SDK, REST API or MCP server to the memory engine, which uses hybrid retrieval, lifecycle/truth-maintenance, temporal and session/graph subsystems backed by Qdrant and SQLite or PostgreSQL; optional LLM, Redis and observability services are secondary." width="560">
</picture>

Apps and agents enter through the SDK, REST API or MCP server. The engine routes
retrieval, lifecycle/TMS, temporal facts and session/graph context, persisting
vectors in Qdrant and metadata/lexical/jobs/outbox in SQLite (default) or
PostgreSQL (distributed); LLM, Redis and observability are optional. See
[Architecture](docs/ARCHITECTURE.md) and [detailed architecture](docs/ARCHITECTURE_DETAILED.md).

<picture>
  <img src="docs/assets/screenshots/dashboard-memories.png" alt="HippocampAI React dashboard showing memory search results and a selected memory inspection panel populated with disposable local demo data." width="900">
</picture>

The React dashboard provides search/inspection, graph/temporal views, analytics
and observability; more screenshots are in the [UI guide](docs/UI_GUIDE.md).

## Benchmark comparison

Track A (controlled BM25) and Track B (native HippocampAI engine) share
datasets, commit and retrieval-only adapted protocol but are **never pooled into
one leaderboard**. On LongMemEval-S and LoCoMo the native engine trades latency
for recall; BM25 is a lexical-only control. BEIR SciFact adapted native and BM25
gates pass; NFCorpus is informational.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/recall-latency-pareto-dark.svg">
  <img src="docs/assets/charts/recall-latency-pareto-light.svg" alt="Scatter plot of Recall@5 percent against log-scale P95 latency in milliseconds for HippocampAI native engine and BM25 sparse control across four datasets using matched protocols." width="720">
</picture>

Published separately on their own clean commits: optimized defaults for
LongMemEval-S/LoCoMo, a rejected fast-ceiling ablation, and load tiers (1K/10K
durable plus synthetic 100K read-scale; 1M/10M unavailable, not zero).
Competitors appear only in the methodology/status table. Full gate outcomes, CIs,
variability, CSV data and blockers: [Benchmarks](docs/benchmarks.md).

## Deployment

- **Embedded SDK:** `pip install hippocampai`; connect to Qdrant with local SQLite metadata/cache by default.
- **Standalone API:** `pip install "hippocampai[saas]"`; run `uvicorn hippocampai.api.async_app:app --host 127.0.0.1 --port 8000 --workers 1` with `DEPLOYMENT_PROFILE=standalone DB_TYPE=sqlite CACHE_BACKEND=local`.
- **Distributed platform:** `docker compose -f compose.core.yml up --build -d` is PostgreSQL + Redis + Qdrant staging (not SQLite standalone) on `127.0.0.1:18000`; `docker-compose.yml` adds frontend, Celery/Flower and monitoring. See [Deployment](docs/DEPLOYMENT.md).
- **Dashboard & MCP:** build `frontend/` (`npm install && npm run build`) or use Compose; `hippocampai-mcp` exposes memory tools to MCP hosts. See [UI guide](docs/UI_GUIDE.md) and [MCP server](docs/MCP_SERVER.md).

## Documentation & integrations

Start at the canonical [Documentation index](docs/README.md).

- **Start & concepts:** [Quickstart](docs/QUICKSTART.md) · [Getting started](docs/GETTING_STARTED.md) · [Features](docs/FEATURES.md) · [Memory management](docs/MEMORY_MANAGEMENT.md)
- **Interfaces:** [Python SDK](docs/API_REFERENCE.md) · [REST API](docs/SAAS_API_COMPLETE_REFERENCE.md) · [MCP server](docs/MCP_SERVER.md) · [Integrations](docs/INTEGRATIONS.md)
- **Operations:** [Architecture](docs/ARCHITECTURE.md) · [Configuration](docs/CONFIGURATION.md) · [Deployment](docs/DEPLOYMENT.md) · [Security](docs/SECURITY.md) · [Observability](docs/MONITORING_INTEGRATION_GUIDE.md) · [Benchmarks](docs/benchmarks.md)

## Community, contributing & license

- [Contributing guide](docs/CONTRIBUTING.md) · [Testing guide](docs/TESTING_GUIDE.md) · [Changelog](CHANGELOG.md)
- [GitHub Issues](https://github.com/rexdivakar/HippocampAI/issues) · [GitHub Discussions](https://github.com/rexdivakar/HippocampAI/discussions) · [Discord](https://discord.gg/pPSNW9J7gB)

Apache 2.0 licensed. Historical implementation reports and superseded snapshots
are preserved behind the [Engineering history index](docs/ENGINEERING_HISTORY.md)
and are not current status claims.
