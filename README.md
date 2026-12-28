# HippocampAI

**Self-hosted long-term memory for AI agents and applications.** HippocampAI
combines hybrid retrieval, typed memory, lifecycle/truth-maintenance and durable
storage behind a Python SDK, REST API and MCP server.

[![PyPI version](https://badge.fury.io/py/hippocampai.svg)](https://pypi.org/project/hippocampai/)
[![Python versions](https://img.shields.io/pypi/pyversions/hippocampai.svg)](https://pypi.org/project/hippocampai/)
[![Downloads](https://pepy.tech/badge/hippocampai)](https://pepy.tech/project/hippocampai)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/rexdivakar/HippocampAI/ci.yml?branch=main&label=CI)](https://github.com/rexdivakar/HippocampAI/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-index-brightgreen.svg)](docs/README.md)

## Quickstart (SDK, ~2 minutes)

**Prerequisites:** Python 3.11+, a reachable Qdrant server, and network access
(or a local Hugging Face cache) for first-run model downloads. Optional Redis,
PostgreSQL and an LLM provider are not required for local SDK use.

```bash
pip install hippocampai
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

```python
from hippocampai import MemoryClient

client = MemoryClient(qdrant_url="http://localhost:6333")

memory = client.remember(
    "Alice prefers oat milk and works remotely on Tuesdays",
    user_id="alice",
    type="preference",
)
results = client.recall("Alice's work and coffee preferences", user_id="alice", k=5)
print(results[0].memory.text, results[0].score)
```

**First-run downloads:** the default embedding model
(`BAAI/bge-small-en-v1.5`) and cross-encoder reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded from Hugging Face on
first use unless already cached. Configure `EMBED_MODEL`/`RERANKER_MODEL`, or
set `ENABLE_RERANKING=false` to skip the reranker. Set `LLM_PROVIDER=none` for
retrieval-only operation without any LLM service.

See the [Quickstart guide](docs/QUICKSTART.md) for REST API, MCP and remote-mode
startup, and [Troubleshooting](docs/TROUBLESHOOTING.md) for common setup issues.

## Core capabilities

- **Hybrid retrieval:** dense vectors + persistent SQLite FTS5/BM25 + RRF fusion
  + cross-encoder reranking, with query planning, multi-hop expansion, temporal
  matching and bounded candidate limits.
- **Typed long-term memory:** facts, preferences, goals, habits, events and
  context, with importance scoring/decay, deduplication, TTL/retention policies
  and evidence-preserving consolidation.
- **Truth maintenance and history:** contradiction detection, retraction,
  bi-temporal fact queries, user-scoped isolation and staged deletion /
  hard-forget workflows with tombstones.
- **Durable consistency and recovery:** mutation outbox/replay, optimistic
  versions and idempotency keys (SQLite or PostgreSQL), backup/restore
  validation, job leases/fencing and hidden-appended child-span indexing
  (opt-in; disabled by default).
- **Sessions, graph and context:** conversation sessions/summaries, knowledge
  graph links, token-budgeted context assembly and relevance feedback.
- **Self-hosted platform APIs:** FastAPI REST API with auth/tenant scoping and
  rate limits, async Python client, MCP server, multi-agent collaboration and
  React operations dashboard.
- **Observability and deployment modes:** Prometheus metrics, OTLP trace/metrics
  export, structured logs with redaction, and embedded, standalone or
  distributed PostgreSQL/Redis deployments.

## Architecture

```mermaid
flowchart LR
    Apps["Apps, agents and MCP hosts"] --> SDK["Python SDK / Async SDK"]
    Apps --> API["FastAPI REST API"]
    API --> SDK
    Dashboard["React dashboard"] --> API
    SDK --> Retrieval["Hybrid retrieval<br/>vector + BM25/FTS5 + RRF + rerank"]
    SDK --> Lifecycle["Memory lifecycle, TMS, graph, sessions"]
    SDK -. optional cache .-> Redis[("Redis")]
    Retrieval --> Qdrant[("Qdrant vectors")]
    Retrieval --> Lexical[("SQLite lexical/state")]
    Lifecycle --> Meta[("SQLite or PostgreSQL<br/>metadata, outbox, jobs")]
    Lifecycle --> Qdrant
    Workers["SQLite jobs / Celery / RQ workers"] --> Meta
    SDK -. optional LLM .-> LLM["Ollama or hosted LLM"]
    SDK -. metrics/traces .-> Obs["Prometheus / OTLP"]
```

Detailed component design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Benchmark summary

Actual-dataset retrieval-only measurements (adapted protocol, no answer/judge
LLM; track A controls and track B native engine are kept separate). Hardware:
Apple M2 Pro, 16 GB RAM; Qdrant `v1.20.4` local; `LLM_PROVIDER=none`,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, `EMBED_DEVICE=mps`,
`RERANK_DEVICE=mps`, balanced defaults; Phase 86 clean-commit recertification on
`f2def73` (`dirty=False`). Detailed methodology, raw artifacts, P50/P95/P99
summaries, failures and gates are in [docs/benchmarks.md](docs/benchmarks.md),
[docs/PHASE86_FINAL_CERTIFICATION.md](docs/PHASE86_FINAL_CERTIFICATION.md) and
[docs/benchmarks/phase86-certification/README.md](docs/benchmarks/phase86-certification/README.md).

![Benchmark summary](docs/assets/charts/benchmark-summary.svg)

| Dataset (full) | Engine | Recall@5 | Recall@20 | Complete evidence@5 | P50 / P95 / P99 ms | Ingestion rec/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S (500) | HippocampAI | 0.9512 | 0.9914 | 0.9085 | 96.4/153.7/222.8 | 75.3 |
| LongMemEval-S (500) | BM25 control | 0.9180 | 0.9809 | 0.8511 | 8.6/9.3/10.5 | 5521.8 |
| LoCoMo (1,986 QA) | HippocampAI | 0.6124 | 0.6876 | 0.5682 | 50.5/67.5/118.1 | 256.9 |
| LoCoMo (1,986 QA) | BM25 control | 0.4853 | 0.6358 | 0.4541 | 4.5/5.4/5.7 | 219041.4 |
| BEIR SciFact (5,183 docs / 300 q) | HippocampAI (adapted) | 0.7329 | 0.8602 | 0.7100 | 108.4/126.6/243.3 | 21.9 |
| BEIR SciFact (5,183 docs / 300 q) | BM25 control | 0.7226 | 0.8259 | 0.7000 | 169.3/184.1/300.3 | 39616.4 |

**Honest status (clean commit `f2def73`, `dirty=False`):** LongMemEval full gate FAIL (complete session@5 0.8915 vs target >=0.92; passes: Recall@5 0.9512 >=0.95, Recall@20 0.9914 >=0.99, complete evidence@5 0.9085 >=0.90, complete returned-evidence@5 0.9064 >=0.90, complete session@20 0.9809 >=0.90, complete evidence@20 0.9872 >=0.90). Engineering gate FAIL (Recall@5 0.9512 vs >=0.97; complete session@5 0.8915 vs >=0.95; P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=200 rec/s; complete returned-evidence@5 0.9064 >=0.90 PASS). Performance targets FAIL (P95 153.7 ms vs <=100 ms; ingestion 75.31 rec/s vs >=100 rec/s; mean context tokens 3205.4 <=4096 PASS). LoCoMo full gate FAIL (Recall@5 0.6124 vs >=0.75; multi-hop Recall@5 0.3724 vs >=0.50; ingestion 256.89 rec/s >=250 PASS). LoCoMo engineering gate FAIL (Recall@5 0.6124 vs >=0.85; multi-hop 0.3724 vs >=0.75; P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). Regression guard FAIL (complete evidence@5 0.5682 vs >=0.80; complete session@5 0.7998 vs >=0.85). Performance targets FAIL (P95 67.5 ms vs <=50 ms; ingestion 256.89 rec/s >=250 PASS). BEIR SciFact native adapted nDCG@10 0.6776 beats same-commit BM25 0.6645 (historical dense/hybrid controls 0.7200/0.7199); BEIR native and required BM25 gates PASS. Zero failed queries/samples (0/0) across all primary runs; official QA/abstention accuracy is unevaluated (no answer/judge LLM configured); competitor engines remain BLOCKED/blocked_unverified with no fabricated scores.

## Deployment options

- **Embedded SDK:** `pip install hippocampai`; connect directly to Qdrant
  (SQLite metadata/local cache by default).
- **Standalone API:** `pip install "hippocampai[saas]"` and
  `hippocampai-api`, or the isolated Compose stack
  `docker compose -f compose.core.yml up -d` (SQLite metadata, local cache,
  SQLite durable jobs, Qdrant).
- **Distributed platform:** PostgreSQL metadata, Redis cache/coordination and
  Celery/RQ workers; see [Deployment](docs/DEPLOYMENT.md) and
  [SaaS Guide](docs/SAAS_GUIDE.md).
- **Frontend dashboard:** `frontend/` ships a React UI (`npm install && npm run
  build`); operations/deployment guidance is in [UI Guide](docs/UI_GUIDE.md)
  and [Deployment](docs/DEPLOYMENT.md).
- **MCP:** `hippocampai-mcp` exposes memory tools to MCP hosts; see
  [MCP Server](docs/MCP_SERVER.md).

## Documentation

Start at the canonical [Documentation index](docs/README.md).

- **Getting started:** [Quickstart](docs/QUICKSTART.md) ·
  [Getting started](docs/GETTING_STARTED.md) ·
  [Simple API](docs/QUICK_START_SIMPLE.md)
- **Concepts & SDK:** [Architecture](docs/ARCHITECTURE.md) ·
  [Features](docs/FEATURES.md) · [Python API](docs/API_REFERENCE.md) ·
  [Library reference](docs/LIBRARY_COMPLETE_REFERENCE.md)
- **API & integrations:** [REST API reference](docs/SAAS_API_COMPLETE_REFERENCE.md) ·
  [Providers](docs/PROVIDERS.md) · [MCP](docs/MCP_SERVER.md) ·
  [Integrations](docs/INTEGRATIONS.md)
- **Deployment & operations:** [Deployment](docs/DEPLOYMENT.md) ·
  [Configuration reference](docs/CONFIGURATION.md) ·
  [Security](docs/SECURITY.md) · [Backup & recovery](docs/BACKUP_RECOVERY.md) ·
  [Telemetry](docs/TELEMETRY.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
- **Benchmarks & engineering:** [Benchmarks](docs/benchmarks.md) ·
  [Phase 62–70 certification](docs/PHASE62_70_CERTIFICATION.md) ·
  [Gap register](docs/GAP_REGISTER.md) · [Engineering progress](docs/ENGINEERING_PROGRESS.md) ·
  [Changelog](CHANGELOG.md)

## Community & contributing

- [Contributing guide](docs/CONTRIBUTING.md) · [Testing guide](docs/TESTING_GUIDE.md)
- [GitHub Issues](https://github.com/rexdivakar/HippocampAI/issues) ·
  [GitHub Discussions](https://github.com/rexdivakar/HippocampAI/discussions) ·
  [Discord](https://discord.gg/pPSNW9J7gB)

Apache 2.0 licensed. Historical phase reports and superseded snapshots live
under [docs/archive/](docs/archive/README.md) and are not current status claims.
