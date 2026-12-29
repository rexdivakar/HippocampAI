# Phase 98: Coverage Additions and Retrieval-Quality Diagnosis

Status: **PARTIAL / UNMET** — critical uncovered modules gained meaningful
functional tests, and retrieval-quality ablations were measured on clean
diagnostic slices; the combined meaningful-coverage >= 85% target and all
retrieval-quality targets remain **UNMET**. No tests were removed and no
quality gate/threshold or benchmark-specific logic was introduced. Official
QA/judge, competitor, 1M/10M and sparse/late-interaction blockers remain as
recorded in Phase 92/93/97.

## Retrieval-quality diagnosis (candidate vs ranking)

Reused clean diagnostic artifacts from the pinned LoCoMo/LongMemEval datasets
(no benchmark-specific rules; all options below are generic retrieval
configuration knobs; adapted retrieval-only protocol, no QA judge):

### LoCoMo 5-conversation diagnostic (993 questions) — candidate-depth and profile ablations

| Configuration | R@5 | R@20 | Complete evidence@5 | Multi-hop R@5 | P50/P95 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default balanced (`p96-diag`) | 0.6427 | 0.7227 | 0.6042 | 0.3841 | — / 53.0 | 245.0 |
| Default + deeper candidate/final depth (`TOP_K_QDRANT=160, TOP_K_FINAL=80`, `p96-diag80`) | 0.6534 | 0.7420 | 0.6153 | 0.3898 | — / 57.5 | 252.6 |
| `RETRIEVAL_PROFILE=deep` (`p96-deep`) | 0.6917 | 0.8045 | 0.6546 | 0.4105 | — / 107.8 | 246.7 |
| `BAAI/bge-base-en-v1.5` 768-dim embedding (`p96-base3`) | 0.6389 | 0.7197 | 0.6002 | 0.3830 | — / 55.8 | 130.4 |

Deeper depth/profile results from the same 5-conversation diagnostic with
cutoffs up to 80 (`p96-diag80`) show overall R@50 0.8292 / R@80 0.8486 and
multi-hop R@50 0.6141 / R@80 0.6813, complete evidence@5 0.6153 / @50 0.780 /
@80 0.803. On the full Phase 92 raw artifact, only 71.6% of multi-hop
questions have at least one gold evidence turn in the top 20 and only 19.9%
have all gold evidence in the top 20 (gold evidence ranks are frequently inside
top 20 but not top 5). This confirms a two-sided gap: (a) dense/lexical
candidate generation misses some gold evidence even at deep depth, and (b)
existing top-5 ranking/reranking does not assemble multi-evidence sets. Simply
increasing depth or switching to the stronger cached embedding does not close
the targets (LoCoMo R@5 >= 0.85, multi-hop >= 0.75, complete evidence@5 >= 0.80,
complete session@5 >= 0.85); `deep` also doubles tail latency. All remain
**UNMET**; no default behavior was changed.

### LongMemEval ablations (held-out/dev + full clean runs)

Recorded in Phase 96: `BAAI/bge-base-en-v1.5` did not improve dev LoCoMo quality
and halved ingestion throughput; fast reranker tokenizer ceiling 64 improved
dev/holdout latency but regressed full LongMemEval required gates and was left
opt-in only (`RERANK_FAST_MAX_LENGTH` default unset). No benchmark-specific
tokens, question templates, or dataset-specific shortcuts were added.

### NFCorpus / BEIR investigation

Phase 92 adapted BEIR NFCorpus native (R@5 0.1215, nDCG@10 0.3220) closely
tracks its controlled BM25 baseline (R@5 0.1204, nDCG@10 0.3107); the low
absolute score is consistent with the known difficulty of NFCorpus (official
BM25 nDCG@10 ~0.325) rather than a retrieval-engine crash or metric bug. No
new relaxed gate/threshold was introduced; NFCorpus remains an informational
adapted row, while SciFact gates remain unchanged and pass. No dataset-specific
logic was added to chase NFCorpus.

### Blocked quality evaluations

- Official QA answer/judge accuracy for LongMemEval/LoCoMo/MemoryAgentBench
  requires an answer/judge LLM credential or local runtime that is not
  available; all measured scores are retrieval-only adapted-protocol runs.
- Sparse neural/SPLADE and late-interaction model evaluation has no matching
  pinned local model package; stronger/alternative rerankers beyond cached
  MiniLM variants require model downloads/runtime beyond the verified local
  environment. Marked BLOCKED; no cross-encoder or model scores are fabricated.

## Meaningful coverage additions

`tests/test_phase98_coverage_critical.py` adds behavioral tests (no import-only
or artificial padding) for previously low-coverage service/collaboration
modules:

- `multiagent/collaboration.py`: shared-space lifecycle, collaborator
  permissions/invitation enforcement, memory membership add/update/remove,
  permission updates, conflicts and resolution, event filtering, notifications
  and read state, negative/missing paths.
- `pipeline/memory_health.py`: empty/duplicate/stale/outdated-temporal health
  scoring, duplicate clusters/near-duplicate warnings/merge suggestions,
  coverage/type/tag analysis, optional detection toggles and recommendations.
- `pipeline/memory_quality.py`: individual memory health issues (stale, low
  confidence/importance, incomplete, orphaned), clarity/freshness helpers,
  duplicate-cluster actions/canonical selection, topic coverage, store health
  statuses/recommendations and empty-store critical path.
- `pipeline/memory_operations.py`: clone options/templates/instantiation,
  identity/tag/numeric/timestamp/metadata filter matching, batch updates and
  archival, maintenance schedules, archival policy dry-run/live application and
  garbage-collection policies/preservation/dry-run paths.
- `tiered/manager.py`: hot/warm/cold/frozen classification, tier configuration,
  demotion/promotion/compression (LLM-failure fallback), compressed-store
  retention, restore unavailability, tier stats and backend-error accounting.
  The test uncovered and fixed a real correctness bug: tier migration compared
  enum string values lexicographically (`"frozen" < "hot"`), so demotions to
  frozen were misclassified as promotions; migration now compares explicit tier
  lifecycle order and covers demotion/promotion counts accordingly. A Semgrep
  high-severity review finding then identified that activating the COLD/FROZEN
  demotion path would overwrite stored text with a lossy summary while the
  compressed store is process-local and restore is unavailable; demotion is now
  metadata-only (compressed preview kept in memory) so original memory text is
  never irreversibly discarded before a durable archive/restore implementation
  exists, with a regression assertion added.

### Coverage status

Phase 91 measured trusted CI combined meaningful coverage (unit + integration
line union) at **67.99%** (33,819 / 49,738); the unchanged target is >= 85%.
The new Phase 98 tests exercise real uncovered behavior but are far from the
~17-point combined gap across legacy optional services/API/Postgres modules;
the >= 85% target remains **UNMET** and is not claimed as passing. No
coverage-exclusion changes or artificial inflation were made. Final measured
coverage for the release is recorded in the Phase 93 certification manifest
from the final required CI run.

## Sonar new-code issue fix

The final-commit Sonar scan on the merged Phase 96 main commit reported one
new-code violation (`python:S5779`: assert inside try/except catching
`AssertionError`) in `tests/test_phase95_cache_context.py`; the concurrent
update test now raises an explicit `RuntimeError` if the update returns `None`
and still collects it in the thread error list. The other Sonar new-code gate
conditions passed (`new_coverage` 81.3% >= 80, duplicated lines 1.32% <= 3);
overall combined coverage >= 85% remains **UNMET**.

## Honest remaining gaps

- Combined meaningful coverage >= 85% remains **UNMET**.
- LoCoMo/LongMemEval retrieval-quality targets remain **UNMET** per Phase 92
  (candidate + multi-evidence ranking limitations diagnosed above; no
  benchmark-specific or unmeasured change enabled).
- Official QA/judge, LongMemEval-M, MemoryAgentBench QA, competitor engines,
  sparse/late-interaction model evaluations and 1M/10M tiers remain BLOCKED as
  recorded in Phase 92/93/97.
