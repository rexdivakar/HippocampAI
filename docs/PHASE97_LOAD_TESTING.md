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

RESULTS_PLACEHOLDER

## Tests

`tests/test_phase97_load_tiers.py` verifies CPU-time parsing/percentile
helpers, multi-worker Prometheus query-cache metric summation/availability,
and rejection of unsupported >100K tiers. Existing Phase 91 load-script
contract tests are rerun after script updates.

## Honest remaining gaps

- 1M/10M real-infrastructure tiers remain **BLOCKED**; no production capacity
  claim is made from local single-host runs.
- 100K seeding uses synthetic Qdrant vectors because real model ingestion of
  100K records exceeds the interactive local run window; its measured results
  are labelled scale/read evidence, not ingestion certification.
- Load numbers are machine-local (Apple M2 Pro, local Qdrant 1.20.4, local
  SQLite, single host) and are not a distributed deployment SLA.
