# Phase 89: Multi-Hop, Temporal and Multi-Evidence Retrieval

Status: **IMPLEMENTED / MEASURED / PARTIAL** — generic opt-in decomposition,
entity grounding and bounded beam expansion landed on
`phase89-multihop-retrieval`; default behavior preserves the Phase 88
quality/latency baseline. Targets remain unchanged and are reported honestly
below. Official QA/judge accuracy, LongMemEval-M, MemoryAgentBench QA and
competitor comparisons remain **BLOCKED** per Phase 85/86.

## Implemented capabilities (opt-in, default-safe)

1. **Generic temporal/relational chain decomposition** (`retrieval/query_plan.py`,
   config `MULTI_HOP_TEMPORAL_EXPANSION=false`): bounded linear parsing splits
   relational chains (`before`, `after`, `when`, `while`, `then`, `until`,
   `since`, `during`, `following`) into aspect clauses only when both sides
   have substantive content, skipping leading question words (`When did ...?`)
   and simple single-target queries. Subquery count stays bounded by
   `MAX_CLAUSES=4` and parsing is linear in clipped query length; no
   dataset-specific question templates or shortcuts are used. Default-off
   because enabling globally on the full LoCoMo split increased P95 latency
   (93.2 ms vs 48.3 ms baseline) without improving overall recall.
2. **Entity-grounded subquery variants** (`retrieval/retriever.py`): when a
   decomposed aspect clause is pronoun-led and the query has a single entity,
   the variant is grounded with that entity (e.g. `she moved to Lisbon` →
   `Alice moved to Lisbon`) before batched variant embedding/search. This is
   active for existing decomposed multi-hop plans by default and covered by
   unit tests. Pre-rerank query-entity match overrides and speaker-prefix
   boosts were trialed and **reverted**: full/split diagnostics showed they
   sharply reduced adversarial recall (which deliberately misattributes
   speakers, .587 → .176 on the 2-sample diagnostic for speaker boost) and/or
   displaced fused-score evidence.
3. **Bounded beam/session-neighbour evidence expansion** (opt-in config
   `RETRIEVAL_SESSION_NEIGHBOR_CANDIDATES=false`): the existing adjacency beam
   over the durable lexical index now supports an explicit anchor budget
   (`anchor_limit=4` for multi-hop plans) and pulls bounded adjacent-turn
   candidates around top session anchors into the existing rerank budget.
   Unconditional expansion on all aggregation/multi-evidence plans was trialed
   and reverted after lowering recall and increasing latency; the default
   automatic neighbour score propagation and evidence-aware diversity order
   remain. Multi-session aggregation uses existing session-scoped scoring/boost
   and soft session caps for explicit multi-session/comparison queries.
4. **Confidence/timeout fallback**: uncertainty-gated rerank escalation and
   pair caps remain unchanged; rerank deadline/timeout falls back to fused
   order without dropping evidence (unit-tested), and lexical/vector outage
   paths degrade safely. A pre-rerank confidence escalation overlay for
   temporal/entity queries was trialed and reverted because it did not improve
   recall while increasing tail latency; plain queries remain single-pass.
5. **Hard context budgets and existing capabilities**: harness
   tokenizer-counted 512–8192 budgets and serialized-context trimming stay
   unchanged; configured query character/token clipping bounds all parsing.
   Existing durable entity alias resolution, temporal date/month normalization
   and temporal scoring, knowledge-update recency weighting and exact
   identifier matching are preserved; no threshold was weakened and no
   hidden/fabricated data is used.

## Measurements and honest gap analysis

Full LoCoMo (10 samples / 1,986 questions) clean-state baseline from Phase 88
(`p88-full3`): Recall@5 0.6175, multi-hop Recall@5 0.3663, complete
evidence@5 0.5748, complete session@5 0.7978, mean context 495.3 tokens,
P50/P95/P99 34.4/48.3/82.3 ms, ingestion 252.4 rec/s. Default Phase 89 output
keeps this behavior unchanged: every new expansion/grounding path is gated by
default-off configuration flags (`MULTI_HOP_TEMPORAL_EXPANSION`,
`RETRIEVAL_SESSION_NEIGHBOR_CANDIDATES`) and the regression suites pass. The
pre-gating diagnostic run `p89-loco11` (pronoun grounding on existing
multi-hop plans only) measured R@5 0.6125, multi-hop 0.3687, complete
evidence@5 0.5687, P95 49.1 ms, which confirmed that even that narrow default
change regressed overall recall; it is now gated behind the opt-in flag too.

Diagnostic ablations on the same dataset split:

| Attempt | Result vs Phase 88 baseline | Decision |
| --- | --- | --- |
| Temporal chain decomposition enabled globally | Overall R@5 0.6161 vs 0.6175; multi-hop 0.3633 vs 0.3663; P95 93.2 ms vs 48.3 ms | Keep opt-in default off |
| Pre-rerank entity-match ordering | 2-sample R@5 0.5912 vs ~0.633; adversarial 0.444 vs ~0.613 | Reverted |
| Speaker-prefix entity boost | 2-sample R@5 0.5369; adversarial 0.176 vs ~0.613 (adversarial questions swap speakers) | Reverted |
| Unconditional session-neighbour expansion | 2-sample R@5 0.6377 vs 0.6394; multi-hop 0.344 vs 0.356; P95 94.8 vs 62.8 ms | Keep opt-in only |
| Facet expansion on aggregation plans | 2-sample R@5 0.6366 (no gain), higher P95 | Remains opt-in existing flag |
| Forced diversity/soft session cap for aggregation | 2-sample multi-hop R@5 0.336 vs 0.356 | Reverted |
| Rerank timeout fallback | Fused-order evidence preserved (unit test) | Kept |

LoCoMo multi-hop category is multi-evidence aggregation (many questions have
4–6 gold evidence turns across sessions, while top-5 can return at most five
turns). Failure analysis (`p89_diag_miss.py`, sample 0, 32 multi-hop
questions) showed: gold-recall 23/74 = 0.31 at k=5 while many returned turns
were semantically related turns from the same speaker/session rather than the
exact gold turn; adversarial questions intentionally swap speaker attribution,
blocking speaker-aware filtering. Reaching R@5 >= 0.85 / multi-hop >= 0.75 /
complete evidence@5 >= 0.80 / complete session@5 >= 0.85 requires stronger
multi-evidence candidate generation/reranking (or explicit aggregation
indexes/model changes) and remains **UNMET**; this is not hidden or claimed
passed. LongMemEval engineering targets remain **UNMET** from Phase 88
(R@5 0.9533 < 0.97, complete session@5 0.8936 < 0.95, P95 182.8 ms > 100 ms,
ingestion 67.7 rec/s < 200 rec/s); returned evidence@5 0.9085 and context
3205.6 pass and are unchanged.

## Tests

`tests/test_phase89_multihop_retrieval.py` (6 unit tests): generic temporal
chain decomposition (opt-in) without harming simple/leading-question queries;
pronoun grounding in subquery variants; temporal aspect variant retrieval of
complementary second-hop evidence via bounded fusion; opt-in multi-hop beam
neighbour expansion pulling adjacent-turn evidence with anchor budget 4;
opt-in config defaults/env wiring; rerank timeout fallback preserving
fused-order evidence. Existing query-plan, retrieval-intelligence, contracts,
security, config-reference and Phase 88 tests are rerun for regressions.

## Honest remaining gaps / BLOCKED

- LoCoMo multi-hop/complete-evidence/session quality targets and
  LongMemEval engineering recall/session/latency/ingestion targets remain
  **UNMET** (see table/measurements above); no target is relaxed.
- Official QA/judge accuracy, LongMemEval-M, MemoryAgentBench, competitor
  comparisons, 1M/10M infrastructure tiers and k6/Locust remain **BLOCKED**
  (see Phase 85/86 documentation).
