<!-- HIPPOCAMPAI_BENCHMARK_PUBLISHER -->
### Performance benchmarks

Measured: **2026-12-26 23:57 UTC**

Source: [`057266cd8c8e`](https://github.com/rexdivakar/HippocampAI/commit/057266cd8c8e49c1be7fb1c4d26c1f97f09b739b) | [Workflow run](https://github.com/rexdivakar/HippocampAI/actions/runs/52027897375)

| Benchmark | Ops | Ops/sec | P50 ms | P95 ms | P99 ms | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Rank fusion (1000 candidates) | 100 | 3162.60 | 0.31 | 0.33 | 0.33 | 0 |
| Rank fusion (10000 candidates) | 100 | 261.16 | 3.82 | 3.93 | 4.02 | 0 |
| Memory ingestion | 20 | 20.52 | 46.42 | 54.27 | 84.32 | 0 |
| Memory recall | 20 | 22.56 | 43.47 | 48.52 | 50.32 | 0 |

Environment: GitHub-hosted runner, disposable Qdrant and Redis.

Synthetic workload without external LLM processing.
These results are not production capacity guarantees.
