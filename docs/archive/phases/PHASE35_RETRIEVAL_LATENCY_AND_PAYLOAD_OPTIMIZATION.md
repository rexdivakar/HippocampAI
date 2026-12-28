# Phase 35: Retrieval latency, payload hydration, tenant lexical indexing and rerank budgets

Base: `main` at `c810eb7` (PRs #102 Phase 33 and #103 Phase 34 merged; branch
originally opened from `0e5a552`). This document records the measured latency,
payload and indexing work and honest target status.

## Root causes fixed

### 1. Inverted Qdrant payload hydration flag

`HybridRetriever._search_collection` called
`_vector_only_search(..., self._lexical_store is not None)`, which passed
`include_payload=True` whenever the persistent lexical store existed. Qdrant
therefore returned full payloads (long session text and Phase 33 hierarchy) for
up to 2×200 vector hits every query even though SQLite snapshots were the
intended hydration path. Fixed to request `with_payload=False` when lexical
snapshots exist.

### 2. Lexical snapshot bloat and cross-tenant FTS scans

`lexical_docs.payload` duplicated full raw `text` and `hierarchy`, and both
FTS5 tables ranked all matching documents across tenants before filtering
`user_id` (LongMemEval lexical lookup ~55 ms/query). Changes:

- lexical snapshots store neither `text` nor `hierarchy`; `text` is reconstructed
  from the dedicated column and hierarchy is reconstructed deterministically
  for final excerpts (or fetched explicitly when needed);
- `lexical_docs.tenant_token` and both FTS tables index a deterministic tenant
  token; queries include `tenant_token : "t..." AND (...)` before ranking;
  LongMemEval lexical search drops to ~0.1-5 ms/query (tenant matches warm);
- automatic schema migration (`user_version=2`) adds/populates `tenant_token`
  and rebuilds FTS tables; `migrate_snapshot_payloads`/`compact()` strip legacy
  duplicated text/hierarchy from existing snapshot rows;
- when Qdrant externally deletes/recreates a collection, the next write path
  consumes the store's recreation marker and clears stale lexical rows for that
  collection before inserting new snapshots (`clear_recreated_collections`).

### 3. First-query lexical bootstrap scroll

Batch ingestion wrote snapshot rows without payloads and left
`lexical_sync_state.initialized=false`; every tenant's first recall paid a
Qdrant scroll bootstrap (500 cold first queries on LongMemEval). Batch/single
write paths now store compact payload snapshots and advance the durable
checkpoint (`mark_lexical_synced`) at the completed mutation version. Cold
LongMemEval queries dropped from ~237 ms median to ~72 ms median.

### 4. Final-only deterministic excerpts

Phase 33 excerpted every reranked long candidate before top-k selection and
lazily fetched hierarchy descriptors for all returned long results (~15 ms/query
sweep). Excerpting now runs only on final returned results; stored canonical
descriptors are used when present, otherwise deterministic spans are built from
raw text via the same canonical range builder without a Qdrant round trip.
Returned excerpt provenance records `hierarchy_source:
"deterministic_text_spans"` in that path.

### 5. Rerank budget, query cap and telemetry config

- Balanced default cap 20 candidates (`RERANK_BALANCED_MAX_CANDIDATES`), deep
  retains `RERANK_MAX_CANDIDATES`; small-k floor remains `max(10, 3*k)` so the
  existing k=5=15 test contract is preserved.
- Default `TOP_K_QDRANT=80` (from 200), `RERANK_MAX_PAIR_TOKENS=64` (document
  preview 256 chars), new `RERANK_MAX_QUERY_CHARS=160` to bound long-question
  pair cost; cache key includes both budgets; deep/quality override
  `RERANK_BALANCED_MAX_CANDIDATES=60 RERANK_MAX_PAIR_TOKENS=128
  TOP_K_QDRANT=200` restores Phase 31 depth.
- `ENABLE_TELEMETRY` is now a real config field; disabling it skips trace
  creation and per-result Pydantic search-event construction.
- `bench/eval` records per-question `retrieval_profile`, `rerank_skipped`,
  `rerank_pairs`, `rerank_calls` plus overall `mean_rerank_pairs`,
  `mean_rerank_calls`, `rerank_skipped_questions`; provenance captures all
  latency-affecting environment knobs and engine settings.

## Measured results (preliminary working-tree, actual datasets)

Artifacts: `docs/benchmarks/phase35-certification/`. Both runs use defaults above,
`ENABLE_TELEMETRY=false`, `LLM_PROVIDER=none`, retrieval-only `--no-qa`, label
`preliminary`, track `B_native_memory_engine`, Qdrant v1.20.4, local MPS/CPU.
Working-tree dirty runs; clean-commit recertification remains Phase J.

| Dataset / metric | Phase 31 preliminary | Phase 35 measured | Target | Status |
| --- | --- | --- | --- | --- |
| LongMemEval-S Recall@5 | 0.9374 | **0.9537** | ≥0.95 | **PASS** |
| LongMemEval-S Recall@20 | 0.9941 | **0.9918** | ≥0.99 | **PASS** |
| LongMemEval complete evidence@5 | 0.8936 | **0.9128** | ≥0.90 | **PASS** |
| LongMemEval complete session@5 | 0.8830 | **0.9000** | ≥0.92 | **FAIL** |
| LongMemEval returned-span recall / complete @5 | n/a | **0.5840 / 0.4468** | 0.90 evidence | **FAIL (separate accounting)** |
| LongMemEval mean context tokens | 4,042.9 | **3,947.6** | ≤4,096 stretch | **PASS** |
| LongMemEval P50/P95 | 340.7 / 433.4 ms | **71.7 / 93.6 ms** | P95 ≤100 ms | **PASS** |
| LongMemEval ingestion | 80.98 rec/s | **72.0 rec/s** | ≥100 rec/s | **FAIL (hierarchy/full-text categorization cost)** |
| LoCoMo Recall@5 | 0.6848 | **0.5894** | ≥0.75 | **FAIL (depth tradeoff)** |
| LoCoMo multi-hop Recall@5 | 0.4021 | **0.3274** | ≥0.50 | **FAIL** |
| LoCoMo Recall@20 | 0.7793 | **0.6506** | — | lower with cap20 |
| LoCoMo complete evidence@5 | 0.6376 | **0.5469** | — | lower with cap20 |
| LoCoMo mean context tokens | 522.2 | **482.9** | ≤8,000 | **PASS** |
| LoCoMo P50/P95 | 91.5 / 103.2 ms | **43.4 / 48.9 ms** | P95 ≤50 ms | **PASS nominal** (CI upper 50.31) |
| LoCoMo ingestion | 177.0 rec/s | **156.8 rec/s** | ≥100 rec/s | **PASS** |
| Failed queries / samples | 0 / 0 | **0 / 0** | 0 | **PASS** |

LongMemEval category Recall@5: single-session-user 1.0000, multi-session
0.9112, single-session-preference 0.9667, temporal-reasoning 0.9289,
knowledge-update 0.9861, single-session-assistant 1.0000. LoCoMo category
Recall@5: temporal 0.6789, open_domain 0.3015, multi_hop 0.3274, single_hop
0.6825, adversarial 0.5706.

### Latency/recall Pareto evidence (same hardware, existing ingested data)

- LongMemEval tuning (full 500): balanced cap20 + tok64 + top80 p50 71-105 /
  p95 87-93 ms with Recall@5 ~0.950; cap15 drops latency but recall ~0.941-0.945;
  cross-encoder document preview 384/512 chars did not improve recall over 256
  chars. Deep/quality old depth (~60 pairs) costs ~130-180 ms P95.
- LoCoMo full quality-depth run (cap60/tok128/top200, pre-defaults): Recall@5
  0.6858, multi-hop 0.4021, P95 98.9 ms. Default cap20/tok64/top80: P95 48.9 ms,
  Recall@5 0.5894, multi-hop 0.3274. Smaller rerank models (L-2/TinyBERT/L-4)
  and two-stage Tiny→L-6 reranking were measured on the same collection and
  did not dominate: Tiny/L-2 recall remained ~0.55-0.62 with P95 53-68 ms (L-4
  ~0.58 at 104 ms); two-stage k=20 was ~0.619 at 92 ms in subset tuning.
- ONNX/CoreML reranker backends were attempted: torch legacy ONNX export works,
  but ORT CPU is 1.2-1.9 s per 60 pairs (against ~50-100 ms MPS); CoreML EP
  fails on dynamic shapes and is ~0.73 s on fixed 32×128; `optimum` import still
  fails against transformers 5.27.1. These remain disabled/documented blockers.

### Stage profile (steady-state, local Qdrant/MPS, telemetry off)

Representative query decomposition after these fixes:

- LongMemEval (20 sessions long-document query, fresh user after write-path
  checkpoint): embedding ~7-9 ms, two-collection vector+lexical search ~6-8 ms,
  reranker (20 pairs, 64-token doc preview, 160-char query cap) ~40-62 ms,
  deterministic excerpt selection ~3-4 ms, client/visibility/tracking overhead
  ~3-6 ms. Cold first query includes lazy model load (~130-200 ms) and is
  reported in the full p95 population (1/500 LongMemEval query had
  `deadline_timeout` on model-load contention; fallback order preserved).
- LoCoMo (short turns): embedding ~6-9 ms, search ~8-12 ms, reranker 20 short
  pairs ~15-25 ms, client overhead ~2-5 ms. Remaining latency work: preloading
  warm models in dedicated readiness paths and Phase C retrieval quality.

## Honest remaining gaps

- LoCoMo targets (Recall@5 75%, multi-hop 50%) remain unmet; default balanced
  cap20 trades recall for the 50 ms P95 target. The quality override is explicit
  in ADR 0008 and does not silently change gates.
- LongMemEval complete session coverage@5 0.9000 misses 0.92; returned-span
  evidence (exact gold text inside returned excerpt) is only 0.5840 recall /
  0.4468 complete, far from the 90% evidence target. Long raw sessions are
  retrieved as whole-session memory IDs but 1,800-char excerpts rarely include
  all gold turns; multi-span/context expansion or chunked evidence retrieval is
  needed.
- LongMemEval ingestion 72.0 rec/s fails 100/s; hierarchy hashing/payload size
  and full-text categorization cost regressed from Phase 31's 80.98/s.
- Official QA/judge scoring, MemoryAgentBench competencies, BEIR full
  comparisons, competitors, large scale and clean-commit recertification remain
  externally blocked/pending as tracked in the checklist.
