# Phase 2 isolated baseline and profile (2026-12-25)

Measured on `main` engine code `99d2ebc` plus only the benchmark runner tests
(`db415d3`). This is a current HippocampAI smoke baseline, not a competitor
comparison and not a production-capacity claim.

## Environment and workload

- **Services:** provided non-loopback Qdrant (version 1.20.2) and Redis DB15;
  isolated collection namespace per run (`phase2bench_<random>`), all run-created
  collections removed afterwards.
- **Hardware/runtime:** macOS 15.8.4 arm64, Python 3.13.17, CPU embedding/reranker.
- **Model:** `BAAI/bge-small-en-v1.5`; `LLM_PROVIDER=none`, cloud disabled.
- **Workload:** `bench.compare_memory.synthetic("smoke")` (seed 24012, K=5):
  24 synthetic users, 72 records, 48 questions (24 fact/location, 24
  preference/editor). The harness also runs a warm-up record/query and two
  cross-user isolation controls outside the scored 48 questions.
- **Provenance:** full raw result for run 1 is stored in
  [`docs/benchmarks/phase2-smoke-20261225.json`](benchmarks/phase2-smoke-20261225.json)
  with the rendered report in
  [`docs/benchmarks/phase2-smoke-20261225.md`](benchmarks/phase2-smoke-20261225.md).

### Reproduce

```bash
set -a; . ./.env; set +a
export BASELINE_ALLOW_REMOTE=1  # only for an explicitly provided disposable instance
export LLM_PROVIDER=none ALLOW_CLOUD=false HIPPOCAMPAI_USER_AUTH=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
.venv/bin/python -m bench.run_isolated_baseline --profile smoke \
  --output reports/phase2-smoke
```

`bench.run_isolated_baseline` refuses non-loopback services unless
`BASELINE_ALLOW_REMOTE=1`, generates a unique `phase2bench_` collection namespace,
and deletes only collections created by the run (never pre-existing ones).
Profiling output is optional:

```bash
.venv/bin/python -m bench.run_isolated_baseline --profile smoke \
  --profile-dir reports/phase2-profile --output reports/phase2-profile-run
```

## Results — three repeat runs

| Run | Recall@5 | Hit@5 | MRR@5 | Retrieval P50 (ms) | Retrieval P95 (ms) | Ingestion (ops/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.9583 | 0.9583 | 0.7774 | 63.37 | 77.19 | 11.62 |
| 2 | 0.9375 | 0.9375 | 0.7767 | 60.68 | 68.12 | 11.48 |
| 3 | 0.9375 | 0.9375 | 0.7792 | 57.53 | 63.41 | 11.95 |
| **Mean** | **0.9444** | **0.9444** | **0.7778** | **60.53** | **69.57** | **11.68** |
| Range | 0.9375–0.9583 | 0.9375–0.9583 | 0.7767–0.7792 | 57.53–63.37 | 63.41–77.19 | 11.48–11.95 |

Category breakdown (mean across the three runs):

| Category | Queries/run | Recall@5 | Hit@5 | MRR@5 |
| --- | --- | --- | --- | --- |
| fact | 24 | 1.0000 | 1.0000 | 1.0000 |
| preference | 24 | 0.8889 | 0.8889 | 0.5556 |

- **Retention/storage audit:** all three runs retained all 72 expected unique
  texts (0 missing, 0 unexpected); `isolation_passed=true` in every run.
- **Observed variance:** the fact subset was stable at 1.0 across runs; all
  observed misses were in the preference subset (`Recall@5` 22/24 vs 21/24).
  A 48-question smoke subset is useful for regression detection but is not
  sufficient for ranking-quality conclusions.
- **Operational note:** this is a non-loopback service run, so retrieval latency
  includes network round trips; compare future candidates on matched services and
  hardware.

## Profiler hotspots (separate profiled run, excluded from timing table)

The profiled run used the same workload at commit `db415d3`; `cProfile` adds
overhead, so these shares are directional and not absolute latency claims.

- **Ingest (`add`):** 7.10 s under profiler across 75 add calls, including 538
  Qdrant HTTP requests. Remote HTTP/Qdrant I/O dominated (~5.40 s cumulative in
  the httpx client stack), with `write_lock.release` (~5.21 s cumulative, including
  its Qdrant calls), `client._store_unless_duplicate` (~2.32 s), `set_payload`
  (~1.84 s / 150 calls), `retrieve` (~1.56 s / 229 calls), and `upsert`
  (~1.19 s / 79 calls). Embedding compute was a smaller share under this
  workload (e.g. torch linear ~0.30 s cumulative). Candidate follow-ups:
  reduce per-write Qdrant round trips and lock/payload-update overhead, then
  re-measure end-to-end throughput.
- **Recall (`search`):** 3.67 s under profiler across 51 recall calls (48 scored
  + warm-up/isolation). `HybridRetriever.retrieve` took 3.59 s cumulative;
  cross-encoder reranking was ~2.07 s (~56% of retrieve) and Qdrant
  `query_points` (102 calls = two collections per recall) ~0.86 s cumulative
  (~24%); BM25 scoring was ~0.01 s. Candidate follow-ups: profile reranker
  candidate count/batching and caching, and evaluate collection-search round
  trips, without changing retrieval quality or identity semantics.

## Cleanup and limitations

- After all baseline/profile runs, remote Qdrant had **0 collections** and Redis
  DB15/DB14 were empty; the 3 pre-existing DB0 keys were untouched.
- This baseline covers one synthetic smoke workload only. LoCoMo/LongMemEval,
  retention/contradiction/multi-hop, tenant-isolation, concurrency and scale
  tiers remain separate workloads. Do not present these numbers as a public
  competitor leaderboard.
