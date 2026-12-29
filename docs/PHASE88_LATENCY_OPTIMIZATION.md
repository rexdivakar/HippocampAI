# Phase 88: Retrieval Latency Optimization

Status: **IMPLEMENTED / PROFILED / MEASURED / PARTIAL** — measurable
pipeline changes landed on `phase88-latency-optimization`. In the clean-state
full LoCoMo run, P95 latency (48.3 ms) meets the <= 50 ms target and recall
improved; LongMemEval P95 (182.8 ms), LongMemEval engineering quality/ingestion
targets and LoCoMo quality targets remain **FAIL/UNMET** against unchanged
thresholds and are not weakened. Official QA and competitor comparisons remain
**BLOCKED** per Phase 85/86.

## Pipeline profile (full retrieval path, before optimization)

Profiling run: full LoCoMo (10 samples / 1,986 questions), local Qdrant
1.20.4, SQLite metadata/lexical + optional Redis, `LLM_PROVIDER=none`,
`ENABLE_SPAN_VECTORS=false`, `EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`,
`--cutoffs 1,5,10,20 --ingest-batch-size 128 --ingest-mode turn`. The profiler
instrumented the real `HybridRetriever.retrieve` path (query planning,
embedding, lexical sync/precompute, collection searches, hydration, rerank,
feedback read, scoring, excerpts and ordering).

| Stage (before optimization) | Mean ms/query | P95 ms/query | Calls/query |
| --- | ---: | ---: | ---: |
| `retrieve_total` | 46.3 | 65.5 | 1.0 |
| Cross-encoder rerank (`rerank_with_budget`) | 23.2 | 38.9 | 1.46 |
| Collection search (2 typed collections, parallel) | 11.6 | 14.3 | 1.06 |
| ├ Qdrant vector search | 15.6 | 19.0 | 2.13 |
| ├ Lexical FTS search | 3.0 | 5.4 | 2.13 |
| └ Deferred payload hydration (`get_payload_many`) | 1.9 | 4.3 | 2.13 |
| Query embedding | 5.5 | 6.9 | 1.0 |
| Feedback bulk read | 1.4 | 2.1 | 1.0 |
| Persistent lexical sync | 1.1 | 1.0 | 1.0 |
| Multi-hop subquery expansion | 0.9 | 0.0 | 0.03 |

The profile identified four avoidable costs: (1) every persistent-lexical
collection query hydrated all top-80 vector IDs separately from the already
loaded FTS rows (duplicate JSON/SQLite work), (2) `encode_single` and
`CrossEncoder.predict` paid sentence-transformers batching/dataset/padding
driver overhead for one query or one bounded batch, (3) query embedding ran
serially before lexical sync/ranking even though dense and lexical arms are
independent, and (4) unindexed nested lifecycle payload filters slowed Qdrant
filter planning, while per-query durable feedback reads waited behind the
reranker.

## Implemented optimizations

1. **Deferred, bounded candidate hydration** (`retrieval/lexical_store.py`,
   `retrieval/retriever.py`):
   - `PersistentLexicalStore.search(..., include_payload=False)` returns only
     ranked IDs/scores/exact-match flags; the retriever fuses dense + lexical
     rankings first and hydrates only the bounded finalist page
     (`max(k, initial_rerank, candidate_prune_limit, escalation_cap)`,
     expandable on replenishment rounds) in one indexed SQLite query.
     Missing snapshots still fall back to one bounded Qdrant `get_many`.
     Exact identifier hits are explicitly included in the hydration set.
   - Default eager behavior is preserved for filtered scopes, legacy/custom
     stores and callers that need payloads.
2. **Fast single-query embedding path** (`embed/embedder.py`): stock
   `SentenceTransformer` CLS+Normalize models (BGE-small) run direct tokenizer
   -> transformer -> CLS pooling/L2 normalization under `torch.inference_mode`,
   avoiding encode() dataset/batching plumbing. Verified max abs difference
   `2.4e-7` / min cosine `0.9999999` vs `model.encode`; unsupported/mocked
   models fall back to `encode([text])`.
3. **Fast cross-encoder prediction path** (`retrieval/rerank.py`): stock
   single-label `CrossEncoder` transformer layouts tokenize pairs directly and
   call the sequence-classification model under `torch.inference_mode`,
   preserving activation/squeeze semantics (verified bit-identical logits vs
   `CrossEncoder.predict`). Mock/custom/compiled models keep the existing
   bounded executor + deadline path.
4. **Concurrent phase scheduling** (`retrieval/retriever.py`):
   - Query embedding overlaps persistent lexical sync and deferred lexical
     ranking on a bounded executor; the vector is awaited only before Qdrant
     search consumers need it.
   - Bulk feedback scoring is submitted concurrently with bounded reranking.
   - Multi-hop subquery variants and alias second-hop variants batch their
     embeddings in one `encode(texts)` call instead of N serial `encode_single`
     calls (single-variant/legacy embedders still use `encode_single`).
5. **Qdrant filter schema** (`vector/qdrant_store.py`): added payload indexes
   for the nested lifecycle fields already used by fail-closed visibility
   filters (`metadata.retracted`, `metadata.quarantined`,
   `metadata.trust.quarantined`, `metadata.lineage_invalid`,
   `metadata.lineage_status`), preserving exact filter semantics while avoiding
   per-point unindexed payload scans. Existing collections are refreshed on
   explicit schema initialization (indices are idempotent).
6. **Tenant-scoped, version-aware query cache** (`client.py`): synchronous
   `MemoryClient.recall` caches serialized result pages keyed by tenant,
   query, session, k, filters, profile, reranking flag, scoring weights and
   the durable per-tenant write version, with TTL + bounded LRU capacity.
   Cache hits re-validate ownership/active lifecycle state, tombstone
   exclusion and live Qdrant payload state (existence, active/expiry flags,
   ownership, updated/expires timestamps) before returning; any mismatch fails
   closed as a cache miss. Write-version changes automatically miss, and
   feedback updates clear the cache. Cache is disabled when the durable store
   version is unavailable/zero (no-guess/no-stale fallback).
7. **Device portability**: fast paths move inputs to the configured
   `EMBED_DEVICE`/`RERANK_DEVICE` device and return CPU numpy arrays; CPU,
   CUDA and MPS remain supported through the same path with automatic fallback.
8. **Existing latency controls retained**: bounded candidate pruning
   (`RETRIEVAL_CANDIDATE_PRUNE_LIMIT=40`), adaptive uncertainty-gated rerank
   escalation, collection-level search concurrency, lazy hierarchy/excerpt
   handling, and bounded rerank deadlines/queue timeouts are unchanged and no
   quality-preserving threshold was weakened.

## Measurements (clean local runs, unchanged gates)

### Full LoCoMo (10 samples / 1,986 questions)

Artifacts (local diagnostic, not published as final certification yet):
`p88-full3` clean-state final measurement; earlier `p88-full1`/`p88-full2`
used the shared accumulated local `data/` state (run 2 also ran under
background CPU contention) and are disclosed for variance transparency.

| Metric | Phase 86 certified baseline | Phase 88 clean-state full run | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.6124 | 0.6175 | >= 0.85 (eng) | FAIL (quality improved) |
| Multi-hop Recall@5 | 0.3724 | 0.3663 | >= 0.75 | FAIL |
| Recall@20 | 0.6876 | 0.6929 | — | improved |
| Complete evidence@5 | 0.5682 | 0.5748 | >= 0.80 | FAIL (improved) |
| Complete session@5 | 0.7998 | 0.7978 | >= 0.85 | FAIL |
| Mean context tokens | 495.4 | 495.3 | — | stable |
| P50 latency ms | 50.5 | 34.4 | — | improved |
| P95 latency ms | 67.5 | **48.3** | <= 50 | **PASS** |
| P99 latency ms | 118.1 | 82.3 | — | improved |
| Ingestion records/s | 256.9 | 252.4 | >= 250 | PASS |

Run-to-run variance is disclosed: `p88-full1`/`full2` (shared accumulated
`data/` state; run 2 under background browser/helper CPU contention) measured
P95 68.4/90.8 ms and ingestion 227.4/207.7 rec/s. The clean-state run above
used a fresh disposable SQLite state directory and fresh Qdrant collections
for the final committed code including the version-aware query cache; raw
artifacts remain local diagnostics (`p88-full3`) and the later publication
phase regenerates certified artifacts on a clean commit. Latency gates cannot be guaranteed
under concurrent machine load; no values are inferred. The stage profile
remains valid across runs: collection search wall dropped from 11.6 to
~4.4 ms/query and duplicate payload hydration was removed.

### LongMemEval-S full 500

Artifact: `/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p88-lme2`
(fresh disposable SQLite/Qdrant state; `--ingest-mode session`, 500 samples /
500 questions, full LongMemEval-S with token budgets 512–8192). Local
diagnostic run on the same contended battery/machine as the LoCoMo diagnostic
runs, so comparisons to the clean Phase 86 machine are disclosed and not
hidden.

| Metric | Phase 86 certified baseline | Phase 88 full diagnostic | Target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Recall@5 | 0.9512 | 0.9533 | >= 0.97 (eng) | FAIL (improved) |
| Recall@20 | 0.9914 | 0.9935 | >= 0.99 (full) | PASS |
| Complete evidence@5 | 0.9085 | 0.9106 | >= 0.90 | PASS |
| Complete session@5 | 0.8915 | 0.8936 | >= 0.95 (eng) | FAIL |
| Complete returned-evidence@5 | 0.9064 | 0.9085 | >= 0.90 | PASS |
| Mean context tokens | 3205.4 | 3205.6 | <= 4096 | PASS |
| P50 latency ms | 96.4 | 105.5 | — | — |
| P95 latency ms | 153.7 | 182.8 | <= 100 | FAIL |
| P99 latency ms | 222.8 | 250.8 | — | — |
| Ingestion records/s | 75.3 | 67.7 | >= 200 | FAIL |

Quality/context improved slightly (+0.0021 recall, +0.0021 complete evidence
and returned evidence, +0.0021 complete session, context stable at 3205.6
tokens), while measured latency and ingestion were slower than the Phase 86
clean-AC baseline because this diagnostic ran on a contended battery-powered
machine (embedding microbenchmark 14 ms vs 5.8 ms). The engineering P95 <= 100
ms, R@5 >= 0.97, complete session >= 0.95 and ingestion >= 200 rec/s targets
remain **UNMET** and are not claimed as passing.

## Tests

`tests/test_phase88_latency_optimization.py` (11 unit tests): deferred lexical
search preserves rankings without payloads; bounded deferred hydration and
exact-result preservation; precomputed lexical path avoids duplicate search;
batched subquery embeddings; fast embedder direct-path equivalence (fake tensor
modules) and reranker direct-path logits/fallback safety; nested Qdrant payload
indexes; tenant/version-scoped query cache with expiry and write-version
invalidation. Existing retrieval/Qdrant/profile/schema suites were updated only
for the added payload index schema counts and all passed.

## Honest remaining gaps

- LoCoMo P95 <= 50 ms **PASSED in the clean-state full run** (48.3 ms);
  LongMemEval P95 (182.8 ms) and engineering ingestion targets remain unmet,
  and local tail latency is sensitive to machine load as disclosed.
- LoCoMo quality targets (R@5 >= 0.85, multi-hop >= 0.75, complete evidence@5
  >= 0.80, complete session@5 >= 0.85) remain unmet (Phase 89 scope).
- Official QA/judge accuracy, LongMemEval-M, MemoryAgentBench, competitor
  engines, 1M/10M infrastructure tiers and k6/Locust remain **BLOCKED** as
  recorded in `docs/PHASE86_FINAL_CERTIFICATION.md` and
  `bench/benchmark_manifest.json`; nothing blocked is claimed passed.
