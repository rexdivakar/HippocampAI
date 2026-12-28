# Phase 84: Performance, Throughput and Candidate Pruning

Status: **IMPLEMENTED / MEASURED / PARTIAL** (final quiet-machine recertification is repeated in
Phase 86 on the final clean commit). LoCoMo ingestion now meets its >= 250 records/s target;
LME ingestion and both P95 latency targets remain FAIL/unmet.

## Changes

- **Automatic accelerator selection**: `resolve_model_device` selects Apple MPS (or CUDA)
  for embedding/reranking when available and the user did not force a device; explicit
  `EMBED_DEVICE` / `RERANK_DEVICE` values remain honored (`cpu`, `mps`, `cuda`, ...). Device
  participates in embedder cache keys so CPU and MPS instances cannot mix, and is recorded
  in benchmark provenance (`EMBED_DEVICE`, engine settings `embed_device`).
- **Configured candidate pruning**: default `RETRIEVAL_CANDIDATE_PRUNE_LIMIT` is now `40`
  (configured 0 remains available to disable pruning). Unreranked candidate tails are
  dropped after the bounded rerank/backfill window, reducing scoring/feedback/visibility
  work without changing the top-ranked reranked result page.
- **Context-focused excerpt budget** (Phase 83 follow-up): ranks 6-10 keep compact 600-char
  excerpts (long session memories only) while rank-1 non-assistant budgets use 4,200 chars
  and rank-1/2 assistant-recall budgets use 6,000/3,600 chars. Mean LongMemEval context
  tokens dropped to ~3,205 while complete returned-evidence coverage@5 improved to
  **0.9064** (426/470 on the full diagnostic run; prior Phase 83 runs were 424-425/470,
  all >= 0.90 target PASS).
- Config reference regenerated (`docs/CONFIGURATION.md`) and provenance records the new
  device knob.

## Device microbenchmarks (local Apple M2 Pro, BGE-small / MiniLM-L-6-v2)

| Workload | CPU (1 thread) | CPU (4 threads) | MPS |
| --- | ---: | ---: | ---: |
| Embed 64 session-like texts (batch 32, max 512 tok) | 19.18 ms/doc | 9.27 ms/doc | **4.07 ms/doc** |
| Embed 64 session-like texts (batch 128, max 128 tok) | 11.05 ms/doc | n/a | **1.85 ms/doc** |
| Embedding single short query | 9.72 ms | n/a | **5.83 ms** |
| Rerank 20 short pairs (64-token budget) | 45.9 ms | n/a | **15.9 ms** |
| Rerank 32 short pairs | ~71 ms | n/a | **19.9 ms** |

## Full-dataset measurements

### LoCoMo (full 10 samples / 1,986 planned questions; local fresh Qdrant)

Run with MPS + `RETRIEVAL_CANDIDATE_PRUNE_LIMIT=40` (artifact
`/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p84-full-loco/run.json`):

| Metric | Phase 60 clean baseline | Phase 84 diagnostic | Target | Status |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.6117 | **0.6179** | >= 0.85 (engineering) | FAIL (improved) |
| Complete evidence@5 | 0.5682 | 0.5748 | >= 0.80 (regression guard) | FAIL |
| Multi-hop Recall@5 | 0.3706 | 0.3706 | >= 0.75 | FAIL |
| P50 / P95 latency | 56.9 / 75.6 ms | **52.1 / 69.1 ms** | P95 <= 50 ms | FAIL (improved -6.5 ms) |
| Mean context tokens | 495.7 | 495.9 | — | stable |
| Ingestion | 243.7 rec/s | **251.5 rec/s** | >= 250 rec/s | **PASS** |

Candidate-pruning validation on sample 0 (199 questions) with MPS: prune limit 40 gave
identical R@5 (`0.61437`) and complete@5 (`0.57143`) versus unpruned, while P50/P95 latency
improved from 51.0/75.7 ms to 49.2/62.9 ms. Disabling adaptive rerank escalation on full
LoCoMo reduced P95 further to 59.2 ms but lowered R@5 to 0.6063 and multi-hop to 0.3575
(quality regression), so escalation remains enabled. No blind global candidate-depth
increase is used to chase latency.

### LongMemEval-S (full 500 questions; diagnostic artifact)

Artifact `/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p84-lme-mps-prune/run.json`
was executed while other local model tests were running, so quality/context are valid but
**latency and ingestion are only diagnostic, not certified**:

| Metric | Phase 60 clean baseline | Phase 83 role-aware run | Phase 84 diagnostic | Target | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Complete returned-evidence@5 | 0.6191 | 0.9021-0.9043 | **0.9064** | >= 0.90 | **PASS** |
| Returned recall@5 | 0.7202 | 0.9474-0.9502 | **0.9499** | — | improved |
| Recall@5 | 0.9512 | 0.9512-0.9540 | 0.9519 | >= 0.97 (engineering) | FAIL |
| Complete session@5 | 0.8915 | 0.8915-0.8936 | 0.8915 | >= 0.95 (engineering) | FAIL |
| Mean context tokens | 4216.6 | 4001.4 | **3204.8** | <= 4096 | **PASS** (decreased) |
| P50 / P95 latency | 91.3 / 139.1 ms | 122.4 / 211.5 ms (contended) | 150.2 / 244.0 ms (contended) | P95 <= 100 ms | FAIL (must recertify clean) |
| Ingestion | 77.5 rec/s | 69.2 rec/s (contended) | 61.6 rec/s (contended) | >= 200 rec/s | FAIL (must recertify clean) |

The conflicting latency/throughput readings between diagnostic runs are **not hidden**:
they include local CPU/MPS contention from concurrent test runs and a multi-GB durable
SQLite mutation/lexical store that grows during ingestion. Phase 86 repeats both benchmarks
on a quiet final commit before any final performance claim.

## Validation

- `tests/test_phase84_performance.py`: device resolution, reranker explicit device, embedder
  cache separation by device, config defaults/pruning parity, tail-budget gating,
  embedder constructor resolution, create_embedder device wiring and provenance recording
  (8 passed).
- Related Phase 83/81 retrieval/config tests passed with updated budget expectations.
- `scripts/generate_config_reference.py --check` passes on regenerated docs.

## Honest remaining gaps

- LME P95 <= 100 ms and ingestion >= 200 rec/s are unmet (durable metadata/lexical writes
  and rerank tail dominate).
- LoCoMo P95 <= 50 ms is unmet; multi-hop quality is still far from >= 0.75 and remains the
  main retrieval-quality gap.
- Scale tiers (1M/10M) and external load generators remain BLOCKED/unavailable per Phase 85.
