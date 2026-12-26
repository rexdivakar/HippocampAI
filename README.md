<!-- HIPPOCAMPAI_BENCHMARK_PUBLISHER -->
### Performance benchmarks

Measured: **2026-12-26 16:21 UTC**

Source: [`a3761be668f5`](https://github.com/rexdivakar/HippocampAI/commit/a3761be668f5c215c884b45d689f4da126024b97) | [Workflow run](https://github.com/rexdivakar/HippocampAI/actions/runs/51974310269)

| Benchmark | Ops | Ops/sec | P50 ms | P95 ms | P99 ms | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Rank fusion (1000 candidates) | 100 | 3129.91 | 0.31 | 0.34 | 0.36 | 0 |
| Rank fusion (10000 candidates) | 100 | 261.37 | 3.82 | 3.89 | 3.93 | 0 |
| Memory ingestion | 20 | 22.13 | 41.10 | 49.48 | 93.62 | 0 |
| Memory recall | 20 | 22.38 | 43.79 | 51.45 | 52.90 | 0 |

Environment: GitHub-hosted runner, disposable Qdrant and Redis.

Synthetic workload without external LLM processing.
These results are not production capacity guarantees.
