# Benchmarks

HippocampAI includes a reproducible benchmark suite for measuring performance.

## Latest published benchmark results

### CI performance microbenchmarks

**Published for commit:** [`057266cd8c8e`](https://github.com/rexdivakar/HippocampAI/commit/057266cd8c8e49c1be7fb1c4d26c1f97f09b739b)

**Workflow run:** [52027897375](https://github.com/rexdivakar/HippocampAI/actions/runs/52027897375)

**Measured:** 2026-12-26 23:57 UTC — isolated GitHub-hosted runner with disposable local Qdrant and Redis, no external LLM processing. Synthetic workload; not a production-capacity guarantee.

| Benchmark | Ops | Ops/sec | P50 ms | P95 ms | P99 ms | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Rank fusion (1000 candidates) | 100 | 3162.60 | 0.31 | 0.33 | 0.33 | 0 |
| Rank fusion (10000 candidates) | 100 | 261.16 | 3.82 | 3.93 | 4.02 | 0 |
| Memory ingestion | 20 | 20.52 | 46.42 | 54.27 | 84.32 | 0 |
| Memory recall | 20 | 22.56 | 43.47 | 48.52 | 50.32 | 0 |

### Bounded per-tenant BM25 cache microbenchmark

Same run: synthetic in-memory keyword retrieval with bounded per-tenant BM25 cache; **not** end-to-end Qdrant/vector/reranker results.

| Tenants | Memories/tenant | Scroll passes | First-build P95 ms | Cached query P95 ms | Queries/sec | Rebuild reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 500 | 8 | 5.80 | 2.09 | 516.2 | 83.3% |
| 8 | 500 | 16 | 5.24 | 2.14 | 485.3 | 83.3% |
| 16 | 500 | 32 | 6.00 | 2.50 | 425.2 | 83.3% |

Corpus scaling (8 tenants): 250 memories/tenant → cached P95 1.89 ms, 547.3 q/s; 500 → 2.28 ms, 472.1 q/s; 1000 → 2.88 ms, 378.1 q/s; 2000 → 3.97 ms, 272.2 q/s.

Published raw reports: [`benchmark-results` branch](https://github.com/rexdivakar/HippocampAI/tree/benchmark-results).

### Multi-framework evidence-retrieval comparison

**Published for commit:** [`057266cd8c8e`](https://github.com/rexdivakar/HippocampAI/commit/057266cd8c8e49c1be7fb1c4d26c1f97f09b739b)

**Workflow run:** [52027899633](https://github.com/rexdivakar/HippocampAI/actions/runs/52027899633)

**Generated:** 2026-12-27 00:04 UTC — research profile, same local BGE embedding checkpoint across all adapters, K=5, no answer-generation LLM (Mem0 inference disabled; Graphiti deterministic no-LLM extraction/episode BM25). Separate GitHub-hosted CPU runners; single-run timings after warmup. **Evidence-retrieval subsets, not official end-to-end QA leaderboard scores.** Zep Cloud absent because repository secret `ZEP_API_KEY` is not configured; Zep/Graphiti OSS (Neo4j) is shown.

#### Synthetic workload

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 288 | 96 | 86.5% | 86.5% | 0.762 | 291.40 | 402.20 | 33.53 | 0/480 |
| Mem0 OSS | 288 | 96 | 76.0% | 76.0% | 0.614 | 11.62 | 18.32 | 86.03 | 0/480 |
| LangGraph InMemoryStore | 288 | 96 | 76.0% | 76.0% | 0.614 | 19.50 | 20.08 | 64.38 | 0/480 |
| Zep/Graphiti OSS (Neo4j) | 288 | 96 | 100.0% | 100.0% | 0.694 | 9.47 | 20.10 | 28.87 | 0/480 |

#### LongMemEval-S fixed retrieval subset

| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HippocampAI | 4125 | 6 | 100.0% | 91.7% | 1.000 | 3395.64 | 4037.65 | 13.59 | 0/30 |
| Mem0 OSS | 4125 | 6 | 83.3% | 75.0% | 0.833 | 16.43 | 17.40 | 23.16 | 0/30 |
| LangGraph InMemoryStore | 4125 | 6 | 83.3% | 75.0% | 0.833 | 30.24 | 36.21 | 16.14 | 0/30 |
| Zep/Graphiti OSS (Neo4j) | 4125 | 6 | 100.0% | 91.7% | 0.867 | 44.52 | 101.10 | 48.10 | 0/30 |

Dataset provenance: LongMemEval-S SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`; embedding `BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Raw tables, methodology and category breakdown: [`comparison-results` branch](https://github.com/rexdivakar/HippocampAI/tree/comparison-results).


## Quick Start

Run benchmarks with a single command:

```bash
# Full benchmark suite
python -m bench.run_benchmarks

# Quick benchmark (reduced iterations)
python -m bench.run_benchmarks --quick

# Custom configuration
python -m bench.run_benchmarks \
  --api-url http://localhost:8000 \
  --ingestion 200 \
  --retrieval 100 \
  --context 50
```

## Isolated external-service baseline

To run the deterministic 48-question smoke protocol against an explicitly
provided Qdrant/Redis test instance without weakening the localhost-only CI guard:

```bash
set -a; . ./.env; set +a
export BASELINE_ALLOW_REMOTE=1   # required for non-loopback services
python -m bench.run_isolated_baseline --profile smoke --output reports/phase2-smoke
```

The runner requires a unique `phase2bench_` collection namespace, snapshots
pre-existing collections, and removes only collections created by the run. Add
`--profile-dir reports/phase2-profile` to capture `ingest`/`recall` cProfile
outputs. See [Phase 2 isolated baseline and profile](PHASE2_BASELINE.md) for the
current measured baseline and safety/cleanup details. This runner is for
baseline/profiling only; the published framework comparison still runs in its
isolated GitHub Actions workflow.


## Phase 20 scalable retrieval benchmark

`bench/scalable_retrieval.py` complements the isolated CI benchmark with a
synthetic keyword-retrieval workload that exercises the bounded per-tenant BM25
cache across tenant counts and corpus sizes. The scheduled/manual GitHub Actions
benchmark workflow (`qdrant-cloud.yml` -> `benchmark` + `publish-benchmark`)
runs `bench/ci_scalable_benchmark.py`, renders graphs with
`scripts/render_phase20_scalable_report.py`, and publishes the SVG graphs plus
JSON data to the `benchmark-results` branch referenced by README.

Local preview:

```bash
python -m bench.scalable_retrieval --tenants 8 --memories 500 --queries 5
python -m bench.ci_scalable_benchmark
python scripts/render_phase20_scalable_report.py phase20-scalable-retrieval.json \
  /tmp/benchmark-public --commit "$(git rev-parse HEAD)" --run-id 123456789
```

These are synthetic BM25-cache microbenchmarks, not end-to-end Qdrant/vector/
reranker measurements or production-capacity claims.

## What's Measured

### Ingestion Throughput

Measures how fast memories can be added to the system.

- **Metric:** Memories per second
- **Method:** Sequential memory insertion
- **Data:** Synthetic memories (facts, preferences, events)

### Retrieval Latency

Measures search/recall performance.

- **Metrics:** p50, p95, p99 latency in milliseconds
- **Method:** Hybrid retrieval (vector + BM25) with reranking
- **Data:** Realistic search queries

### Context Assembly

Measures the automated context pack generation.

- **Metrics:** Latency and throughput
- **Method:** Full pipeline (retrieve → rerank → dedupe → compress)
- **Data:** Varied queries with token budget constraints

## Running Benchmarks

### Prerequisites

1. HippocampAI API running:
   ```bash
   docker compose up -d hippocampai
   ```

2. Python environment with dependencies:
   ```bash
   pip install -e ".[all]"
   ```

### Command Line Options

```
python -m bench.run_benchmarks [options]

Options:
  --api-url URL       HippocampAI API URL (default: http://localhost:8000)
  --api-key KEY       API key for authentication
  --ingestion N       Number of memories to ingest (default: 100)
  --retrieval N       Number of retrieval queries (default: 50)
  --context N         Number of context assembly calls (default: 20)
  --output DIR        Output directory (default: bench/results)
  --quick             Run quick benchmark (reduced iterations)
  --verbose           Enable verbose logging
```

### Environment Variables

```bash
export HIPPOCAMPAI_API_URL=http://localhost:8000
export HIPPOCAMPAI_API_KEY=your_api_key
```

## Output

Results are saved in two formats:

### JSON (machine-readable)

```json
{
  "name": "HippocampAI Benchmarks",
  "timestamp": "2024-12-24T10:30:00",
  "system_info": {
    "python_version": "3.12.0",
    "platform": "macOS-14.0-arm64"
  },
  "results": [
    {
      "name": "Ingestion",
      "operations": 100,
      "ops_per_second": 45.2,
      "latency_p50_ms": 18.5,
      "latency_p95_ms": 32.1,
      "latency_p99_ms": 45.8
    }
  ]
}
```

### Markdown (human-readable)

```markdown
# Benchmark Results

| Benchmark | Ops/sec | P50 (ms) | P95 (ms) |
|-----------|---------|----------|----------|
| Ingestion | 45.2    | 18.5     | 32.1     |
| Retrieval | 28.7    | 25.3     | 48.2     |
```

## Interpreting Results

### Ingestion

- **Good:** > 50 ops/sec
- **Acceptable:** 20-50 ops/sec
- **Needs optimization:** < 20 ops/sec

Factors affecting ingestion:
- Embedding model speed
- Vector database write performance
- Network latency

### Retrieval

- **Good:** p95 < 100ms
- **Acceptable:** p95 100-500ms
- **Needs optimization:** p95 > 500ms

Factors affecting retrieval:
- Vector index size and configuration
- Reranker model complexity
- Number of candidates (top_k)

### Context Assembly

- **Good:** p95 < 500ms
- **Acceptable:** p95 500-2000ms
- **Needs optimization:** p95 > 2000ms

Factors affecting context assembly:
- Token budget (larger = more processing)
- Number of candidate memories
- Summarization (if enabled)

## Synthetic Data

The benchmark uses synthetic data generated by `bench/data_generator.py`:

- **Facts:** "Alice works at Acme Corp as an Engineer"
- **Preferences:** "User prefers dark mode"
- **Events:** "Meeting with Bob about project deadline"

This ensures reproducible results without requiring external datasets.

## Customizing Benchmarks

### Adding Custom Benchmarks

```python
from bench.runner import run_benchmark, BenchmarkResult

def my_custom_operation():
    # Your operation here
    pass

result = run_benchmark(
    name="Custom Benchmark",
    operation=my_custom_operation,
    iterations=100,
    warmup=5,
)
```

### Using Custom Data

```python
from bench.data_generator import generate_memories

# Generate 1000 memories for 10 users
memories = list(generate_memories(
    count=1000,
    num_users=10,
))
```

## CI Integration

Add to your CI pipeline:

```yaml
# .github/workflows/benchmark.yml
name: Benchmarks

on:
  push:
    branches: [main]
  schedule:
    - cron: '0 0 * * 0'  # Weekly

jobs:
  benchmark:
    runs-on: ubuntu-latest
    services:
      qdrant:
        image: qdrant/qdrant:latest
        ports:
          - 6333:6333

    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'

      - name: Install dependencies
        run: pip install -e ".[all]"

      - name: Run benchmarks
        run: python -m bench.run_benchmarks --quick

      - name: Upload results
        uses: actions/upload-artifact@v4
        with:
          name: benchmark-results
          path: bench/results/
```

## Troubleshooting

### Connection Refused

Ensure the API is running:
```bash
docker compose up -d hippocampai
curl http://localhost:8000/healthz
```

### Slow Ingestion

Check embedding model:
```bash
# Use a smaller/faster model
export EMBED_MODEL=BAAI/bge-small-en-v1.5
```

### High Retrieval Latency

Tune HNSW parameters:
```bash
export HNSW_M=32
export EF_CONSTRUCTION=128
```

### Out of Memory

Reduce batch sizes:
```bash
export EMBED_BATCH_SIZE=16
```
