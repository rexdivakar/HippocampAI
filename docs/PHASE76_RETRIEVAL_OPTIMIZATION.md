# Phase 76 — Retrieval/ingestion optimization and regression evidence

Status: **IMPLEMENTED / TESTED / PROFILE-BOUNDED.** Changes keep default retrieval
behavior aligned with the clean-commit Phase 62–70 certification (`6965dc8`)
while making bounded candidate pruning and plan-aware automatic profile routing
available through config; span vectors remain `ENABLE_SPAN_VECTORS=false`.

## Changes

1. **Temporal matching normalization** — `retrieval/query_plan.py` accepts
   U.S. `M/D/YY(YY)` and `M/D/YYYY` date terms (plus existing ISO forms),
   normalizing to YYYY-MM-DD and month-name comparisons. Regression test:
   `tests/test_phase76_retrieval_optimization.py::test_temporal_matching_normalizes_us_and_iso_dates`.
2. **Plan-aware automatic profile selection** — `HybridRetriever._resolve_profile`
   now uses `QueryPlan` comparison/multi-hop signals for `profile="automatic"`
   (deep path), keeps exact id lookups on `fast`, and leaves simple queries on
   `balanced`. Regression test:
   `test_automatic_profile_uses_query_plan_for_comparison_and_multi_hop`.
3. **Bounded candidate pruning** — `RETRIEVAL_CANDIDATE_PRUNE_LIMIT` (default
   `0` = disabled, wired through `Config` → `EngineSettings`/SDK/service) caps
   post-fusion candidates before rerank/backfill with breakdown provenance
   (`candidate_prune_limit`, `candidate_prune_dropped`). Disabled by default
   because the full-dataset net-gain ablation is not yet certified; opt in with
   a bounded value after validating your workload. Regression test:
   `test_candidate_pruning_bounds_tail_work_and_preserves_topk`.
4. **Batch composer/hydration regression coverage** — existing bounded lexical
   batch upserts and snapshot hydration without extra Qdrant backend round trips
   are covered by `test_lexical_batch_writes_and_snapshot_hydration_avoid_round_trips`
   in addition to existing ingestion/backend tests (`test_phase36_ingestion_throughput.py`,
   `test_phase35_retrieval_hydration.py`).

## Profile evidence (deterministic in-process stub)

`bench/phase76_profile.py` isolates candidate post-processing with a fake Qdrant
and fake reranker (`docs/benchmarks/phase62-70-certification/retrieval/phase76_profile.json`).
40 queries, 2 collections x 80 docs, balanced hybrid, rerank enabled, k=5:

| Candidate limit | P50 ms | P95 ms | Dropped mean | Top-5 identical to unpruned |
| ---: | ---: | ---: | ---: | --- |
| 0 (disabled default) | 5.1 | 5.5 | 0 | baseline |
| 40 | 1.49 | 1.75 | 120 | yes |
| 80 | 2.51 | 2.86 | 80 | yes |
| 120 | 3.59 | 3.99 | 40 | yes |

This stub isolates pruning/scoring overhead; it is **not** an end-to-end
Qdrant/model benchmark. Published full-dataset metrics remain those of clean
commit `6965dc8`; candidate pruning remains opt-in until a full-dataset
A/B/net-gain artifact is produced.

## Span/async/durability regressions (preserved, tested)

Span indexing remains disabled by default. Existing suites continue to gate:

- batch upsert/outbox/delete/count batching, parent version/text digest,
  generation fencing, deletion cleanup, evidence-preserving preferred spans,
  stale outbox supersession (`tests/test_phase63_span_performance_correctness.py`);
- non-blocking background sync, bounded sync queue, streaming rebuild
  pause/resume/cancel, stale-generation fencing, hard-delete during rebuild,
  missing-parent filtering, parent fallback (`tests/test_phase46_span_correctness.py`);
- shared PostgreSQL coordination/generation visibility across two instances
  (`tests/test_phase46_postgres_coordination.py`, integration-marked).

Prior Phase 63 ablation evidence showed span vectors add large ingestion/latency
cost without meaningful retrieval gain; they remain disabled by default.

## Reproduce

```bash
.venv/bin/python bench/phase76_profile.py \
  --output docs/benchmarks/phase62-70-certification/retrieval/phase76_profile.json
.venv/bin/python -m pytest tests/test_phase76_retrieval_optimization.py \
  tests/test_phase63_span_performance_correctness.py tests/test_phase46_span_correctness.py -q
```
