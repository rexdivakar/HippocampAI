# Phase 68 — scale and concurrency profiling (honest local evidence)

Artifact: `docs/benchmarks/phase62-70-certification/scale/phase68_profile.json`
Command:

```bash
python -m bench.phase68_profile --tiers 1000,10000,100000 \
  --tenants 8 --queries-per-tenant 5 --concurrency 1,10,50,100 \
  --concurrency-documents 10000 \
  --output docs/benchmarks/phase62-70-certification/scale/phase68_profile.json
```

Workload: synthetic tenant-isolated per-tenant BM25-cache / keyword retrieval
microbenchmark (in-memory Qdrant stub, no embeddings/reranker). It is **not** an
end-to-end Qdrant vector/reranker capacity certification or a production SLA.

## Measured scale tiers (8 tenants, 5 queries/tenant)

| Documents | Status | Cached query P50 / P95 ms | Cached QPS | First-build P95 ms | Scroll passes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,000 | MEASURED | 2.45 / 2.82 | 395.8 | 4.93 | 16 |
| 10,000 | MEASURED | 4.19 / 5.23 | 235.0 | 20.21 | 16 |
| 100,000 | MEASURED | 22.50 / 26.10 | 43.9 | 366.60 | 16 |
| 1,000,000 | **BLOCKED** | — | — | — | — |
| 10,000,000 | **BLOCKED** | — | — | — | — |

Peak process RSS after the profile: **708.6 MB**. Build/ingest is warm-only cache
build inside the measured first query; scroll passes stay at `2 * tenants` (no
per-query rescans), and tenant isolation checks passed for every measured tier.

## Measured concurrency tiers (10,000 documents, 8 tenants, 20 queries/worker)

| Concurrency | Status | Queries | Errors | Isolation failures | P50 / P95 ms | Throughput QPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | MEASURED | 20 | 0 | 0 | 3.91 / 4.46 | 252.6 |
| 10 | MEASURED | 200 | 0 | 0 | 37.49 / 57.01 | 259.7 |
| 50 | MEASURED | 1,000 | 0 | 0 | 190.37 / 287.31 | 257.5 |
| 100 | MEASURED | 2,000 | 0 | 0 | 381.12 / 395.49 | 259.8 |

Observation: this Python/in-process keyword path saturates at ~260 QPS across
1–100 concurrent callers; adding concurrency increases tail latency roughly
linearly (CPU/GIL contention) without adding throughput. That is reported as a
real limitation, not claimed as horizontal scaling. The REST/Qdrant service may
scale differently and requires a real API service + k6/Locust run, which is
blocked locally (no k6 binary/Locust package and no isolated seeded API service).

## Stretch targets and blockers

- **1M–10M documents**: not executed locally; recorded explicitly as `BLOCKED`
  in the artifact with reproduction instructions. They require dedicated host
  memory/time (100K already used ~709 MB peak in this Python stub) or a
  distributed/cluster harness; no estimated score is reported.
- **End-to-end Qdrant/vector/reranker scale**: requires dedicated Qdrant server
  capacity, embedding compute budget and isolated collections; local Qdrant is
  used for functional dilation/scale tests only, not certified for 1M–10M.
- **HTTP concurrency probes**: `bench/loadtest/k6_retrieval.js` and
  `bench/loadtest/locustfile.py` exist and are pinned for reproduction; local
  run is blocked on missing k6 binary/Locust package and seeded API service.
- **Phase 66/69 dependency/security/operational artifacts** are documented in
  `docs/PHASE66_BENCHMARK_PROTOCOLS.md` and `docs/PHASE69_RELIABILITY.md`.

No unmeasured tier is interpolated or reported as a pass.
