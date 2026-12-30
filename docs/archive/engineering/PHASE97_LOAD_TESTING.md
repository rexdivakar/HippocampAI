# Phase 97: External Load Generators and Real Local Scale Tiers

Status: **MEASURED / PARTIAL** — real k6 and Locust generator runs against the
isolated public async REST API on real local Qdrant/SQLite for 1K, 10K and
100K tiers; 1M/10M real-infrastructure tiers remain **BLOCKED** and documented
honestly. No production data was used or modified; no small-memory test is
presented as production capacity.

## Generator availability and repository scripts

- Local binaries/packages used for the measured runs (not added as project
  dependencies): `k6 v2.4.0` (macOS arm64 release archive) and `locust 2.49.0`
  (installed in a temporary local target and invoked with
  `python -m locust`). Exact paths/versions are recorded in each artifact.
- `bench/loadtest/k6_retrieval.js`: public REST recall load with configurable
  `API_URLS` (multi-worker), `USER_IDS` (multi-tenant), `QUERY_MODE=cold`
  (unique query per iteration) or `warm` (repeat stable query for cache hits),
  k6 thresholds, and a non-empty recall counter.
- `bench/loadtest/locustfile.py`: weighted mixed operations when
  `MIXED_OPS=true` (recall 7, remember 1, update 1, delete 1) with tenant
  selection, seeded memory-ID queues for safe updates/deletes, cold/warm query
  modes, and read-only mode for synthetic-vector tiers. Credentials remain
  environment-only and never committed.
- `bench/loadtest/phase97_load_tiers.py`: starts isolated fresh SQLite state
  and disposable local Qdrant collections, seeds exactly 1K/10K/100K records,
  starts one or two API worker processes, warms tenants, runs k6 cold/warm
  scenarios and Locust mixed/read scenarios, scrapes Prometheus query-cache
  hit/miss counters, samples server CPU/RSS, measures Qdrant index lag and disk
  use, checks graceful restart recovery, cleans disposable state/collections,
  and writes one JSON artifact per tier. It deliberately rejects tiers above
  100K instead of fabricating numbers.
- Blocked-tier records: `docs/benchmarks/phase97-load/blocked/tier_1m.json`
  and `tier_10m.json` record explicit local-capacity blockers with no metrics.

## Tiers and seeding honesty

| Tier | Seed path | What it measures | Honest scope |
| ---: | --- | --- | --- |
| 1K | Production SDK batch ingestion (`MemoryClient.add_memories`, real Qdrant/SQLite/lexical/ledger) before starting API workers | Real REST recall + mixed CRUD + cache + recovery on durable state | Local single-host absolute numbers; not production capacity |
| 10K | Production SDK batch ingestion path | Same real API/DB path at 10K durable records | Local single-host absolute numbers; not production capacity |
| 100K | Deterministic synthetic Qdrant vectors/payloads uploaded directly (real local Qdrant + API server + SQLite/lexical bootstrap) | Qdrant/API/SQLite read scale, cache/lexical behaviour and recovery at 100K points | **Scale/read-only synthetic-vector tier**, not ingestion throughput or model-quality certification |
| 1M | — | — | **BLOCKED**: local 16 GB single-node capacity; dedicated infrastructure required |
| 10M | — | — | **BLOCKED**: beyond local capacity; no extrapolated numbers |

## Measurements

### Measured local tiers (Apple M2 Pro 16 GB, local Qdrant 1.20.4, local SQLite, fresh disposable state)

Exact per-tier artifacts are committed under `docs/benchmarks/phase97-load/`
(`tier_1000.json`, `tier_10000.json`, `tier_100000.json`).

| Metric | 1K (SDK batch seed) | 10K (SDK batch seed) | 100K (synthetic Qdrant seed) |
| --- | ---: | ---: | ---: |
| Seed records / duration | 1,000 / 2.44 s | 10,000 / 25.57 s | 100,000 / 13.14 s |
| Seed throughput | 409.7 rec/s | 391.0 rec/s | 7,612.3 rec/s (direct synthetic upload, not ingestion certification) |
| Qdrant index lag after seed | 17.1 ms | 8.9 ms | 6.0 ms |
| API worker processes | 2 | 2 | 1 |
| Warm-up / lexical bootstrap per tenant | 30–520 ms | 653–951 ms | 1,063–1,347 ms |
| k6 cold (unique queries): requests / rps | 947 / 94.1 | 900 / 89.5 | 177 / 17.2 |
| k6 cold latency P50 / P95 / P99 ms | 64.9 / 78.1 / 92.5 | 68.4 / 95.9 / 114.0 | 405.9 / 566.8 / 602.7 |
| k6 cold HTTP errors / failed individual checks / threshold exit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 176 >300 ms checks / exit 99 (P95 >300 ms) |
| k6 cold cache hits / misses / hit rate | 0 / 947 / 0% | 0 / 900 / 0% | 0 / 177 / 0% |
| k6 warm (repeated query): requests / rps | 2,710 / 270.5 | 2,486 / 248.1 | 2,657 / 265.3 |
| k6 warm latency P50 / P95 / P99 ms | 7.9 / 12.3 / 23.6 | 11.7 / 17.0 / 25.9 | 8.7 / 11.0 / 13.5 |
| k6 warm HTTP errors / failed individual checks / threshold exit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 8 >300 ms checks / 0 |
| k6 warm cache hits / misses / hit rate | 2,695 / 15 / 99.45% | 2,470 / 16 / 99.36% | 2,649 / 8 / 99.70% |
| Locust mixed (recall 7 : remember/update/delete 1 each) requests / rps | 655 / 65.6 | 757 / 75.7 | — (read-only tier) |
| Locust mixed failures / P50 / P95 / P99 ms | 0 / 75 / 200 / 270 | 0 / 56 / 170 / 280 | — |
| Locust mixed cache hits / misses / hit rate | 276 / 182 / 60.26% | 323 / 223 / 59.16% | — |
| Locust read-only requests / rps / failures | — | — | 1,413 / 141.1 / 0 |
| Locust read-only P50 / P95 / P99 ms | — | — | 5 / 12 / 19 |
| Locust read-only cache hits / misses / hit rate | — | — | 1,413 / 0 / 100% |
| Server CPU (sampled children) | 46.1 s | 58.6 s | 30.7 s |
| Server peak RSS (sampled children) | 1.24 GB | 1.19 GB | 0.94 GB |
| SQLite + state files disk | 11.2 MB | 57.9 MB | 166.9 MB |
| Graceful restart recovery OK / latency | PASS / 269.8 ms | PASS / 256.5 ms | PASS / 264.6 ms |

Interpretation (honest):

- k6 cold exercises unique queries (every request a cache miss); k6 warm
  repeats a stable query per tenant and verifies the Prometheus query-cache
  counters. 1K/10K warm hit rates ~99.4% and cold 0% match expected behaviour.
- Locust mixed drives concurrent reads, creates, updates and deletes across
  four tenants on two API worker processes for 1K/10K; all requests succeeded
  (0 failures, 0 error rows) and mixed cache hit rate is lower (~59–60%) because
  write invalidation supersedes query-cache entries, as intended.
- During the initial 1K mixed run, concurrent async audit writes through
  aiosqlite collided with synchronous durable SQLite mutation transactions
  (`database is locked`, 5 s event-loop stalls/1 HTTP 500). The load test
  surfaced this real bug; `auth/db.py` now runs the metadata SQLite pool in
  autocommit mode with explicit `BEGIN` in multi-statement transactions so a
  single mutation statement cannot leave a write transaction pending across an
  `await`. After the fix, 1K mixed completed 655/655 with 0 errors P95 200 ms
  and 10K completed 757/757 with 0 errors P95 170 ms. Auth SQLite tests pass.
- 100K is a deterministic synthetic-vector direct-Qdrant scale tier (storage,
  lexical bootstrap, cache, recovery only): warm cache hits ~99.7%, read-only
  Locust 0 errors, but cold unique-query searches took ~406–603 ms and failed
  the 300 ms k6 P95 threshold (recorded, not hidden). It is not production
  capacity certification, not an ingestion-throughput result and not a model
  quality result. 1M/10M remain BLOCKED with no fabricated metrics.
- 1K/10K seed uses `MemoryClient.add_memories` batch ingestion directly before
  starting API workers; it is not the REST batch endpoint (which loops
  single-record writes), so seed speed is the SDK path measured separately from
  API read/CRUD load.

## Tests

`tests/test_phase97_load_tiers.py` (3 tests) verifies CPU-time
parsing/percentile helpers, multi-worker Prometheus query-cache metric
summation/availability, and rejection of unsupported >100K tiers. The SQLite
auth test suite (`tests/test_sqlite_auth.py`, 16 tests) passes after the
autocommit/transaction fix, and existing Phase 91 load-script contract tests
pass after the k6/Locust script updates. Real load scripts/results were run
with local k6 v2.4.0 and Locust 2.49.0 against isolated state only.

## Honest remaining gaps

- 1M/10M real-infrastructure tiers remain **BLOCKED**; no production capacity
  claim is made from local single-host runs.
- 100K seeding uses synthetic Qdrant vectors because real model ingestion of
  100K records exceeds the interactive local run window; its measured results
  are labelled scale/read evidence, not ingestion certification.
- Load numbers are machine-local (Apple M2 Pro, local Qdrant 1.20.4, local
  SQLite, single host) and are not a distributed deployment SLA.
