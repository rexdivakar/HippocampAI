<!-- HIPPOCAMPAI_BENCHMARK_PUBLISHER -->
### Performance benchmarks

Measured: **2026-12-27 11:36 UTC**

Source: [`f07764c9c873`](https://github.com/rexdivakar/HippocampAI/commit/f07764c9c873cc0c82bfc4a494bd71dddd7c1446) | [Workflow run](https://github.com/rexdivakar/HippocampAI/actions/runs/52102338556)

| Benchmark | Ops | Ops/sec | P50 ms | P95 ms | P99 ms | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Rank fusion (1000 candidates) | 100 | 3442.57 | 0.29 | 0.30 | 0.30 | 0 |
| Rank fusion (10000 candidates) | 100 | 275.76 | 3.58 | 4.07 | 4.21 | 0 |
| Memory ingestion | 20 | 20.24 | 47.23 | 52.82 | 88.45 | 0 |
| Memory recall | 20 | 26.06 | 38.96 | 39.71 | 39.93 | 0 |

Environment: GitHub-hosted runner, disposable Qdrant and Redis.

Synthetic workload without external LLM processing.
These results are not production capacity guarantees.
