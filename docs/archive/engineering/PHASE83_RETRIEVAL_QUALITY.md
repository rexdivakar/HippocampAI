# Phase 83: Retrieval Quality and Evidence Selection

Status: **IMPLEMENTED / MEASURED / PARTIAL** (trusted-commit recertification is repeated in Phase 86).
Do not weaken targets: the LongMemEval engineering gate still requires R@5 >= 0.97,
complete session@5 >= 0.95, complete returned-evidence@5 >= 0.90, P95 <= 100 ms and
ingestion >= 200 records/s; LoCoMo still requires R@5 >= 0.85, multi-hop R@5 >= 0.75,
P95 <= 50 ms and ingestion >= 250 records/s.

## Implementation

### Role-aware bounded message excerpts (`hierarchy/__init__.py`)

Conversation session memories contain both short user facts and long assistant advice
turns that repeat generic query words. The previous line/span scorer filled the
1,800-character excerpt with high-frequency assistant lines and omitted the actual answer
message. `select_hierarchy_excerpt` now:

- Detects conversation headers (`[timestamp] user:` / `assistant:` / `system:`) directly
  from raw text and groups continuation lines into exact whole-message ranges. Non-conversation
  hierarchies keep the legacy span selection path unchanged.
- Priorities user messages for normal questions. Only explicit recall-of-assistant questions
  (`remind me`, `previous conversation ... you`, `you recommended/mentioned/...`,
  `what did ... say`, `trying to recall`) switch to score-ranked all-message ordering.
- Scores messages with stopword-filtered content terms, IDF weighting, bounded
  singular/plural stem matching and length normalization instead of raw substring counts.
- Packs complete source slices without splitting spans, preserves deterministic provenance
  (`char_ranges`, `selected_message_roles`, `selected_span_ids`, truncation flag) and keeps
  a bounded query window when a single message exceeds the budget.

### Bounded adaptive per-rank budget (`retrieval/retriever.py`)

Role-aware packing uses less than the configured excerpt budget for many results. To
recover long answer turns without raising global context, `_result_excerpt_budget`
reallocates only bounded top-ranked result budgets for default-sized configurations
(`excerpt_max_chars >= 1200`):

| Query/result case | Budget (characters) |
| --- | --- |
| Assistant-recall intent, rank 1 | 6000 |
| Assistant-recall intent, rank 2 | 3600 |
| Other query, rank 1 | 1900 |
| Other query, rank 2 | 2100 |
| Remaining ranks / small configured budgets | configured `excerpt_max_chars` (1800 / unchanged) |

No global candidate/rereank budget was increased and span vectors remain disabled by
default.

## Measured results (local diagnostic, full 500-question LongMemEval-S)

Environment: local Qdrant 1.20.4, BGE-small-en-v1.5 embeddings, MiniLM-L-6-v2 reranker,
`LLM_PROVIDER=none`, `ENABLE_SPAN_VECTORS=false`. The run was executed concurrently with
local model experiments, so **quality/context numbers are authoritative; latency and
ingestion throughput are diagnostic-only** and will be repeated on a quiet clean commit in
Phase 86. Raw artifact:
`/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p83-role2-lme/run.json`.

| LongMemEval metric | Phase 60 clean baseline (`6965dc8`) | Phase 83 diagnostic | Target | Status |
| --- | ---: | ---: | ---: | --- |
| Returned-evidence recall@5 | 0.7202 | **0.9502** | — | improved |
| Complete returned-evidence@5 | 0.6191 | **0.9043** | >= 0.90 | **PASS** |
| Recall@5 | 0.9512 | 0.9540 | >= 0.97 (engineering) | FAIL |
| Complete evidence@5 | 0.9085 | 0.9106 | >= 0.90 | PASS |
| Complete session@5 | 0.8915 | 0.8936 | >= 0.95 (engineering) | FAIL |
| Mean context tokens | 4216.6 | **4001.4** | <= 4096 | **PASS** (decreased) |
| P50 / P95 latency | 91.3 / 139.1 ms | 97.6 / 164.6 ms (contended) | P95 <= 100 ms | FAIL (remeasure clean) |
| Ingestion | 77.5 rec/s | 73.0 rec/s (contended) | >= 200 rec/s | FAIL |

Category complete returned-evidence@5: single-session-user 0.9688,
single-session-preference 0.9667, knowledge-update 0.9722, temporal-reasoning 0.8819,
multi-session 0.7934, single-session-assistant **1.0000** (previously 0.6071).
The small residual gap is dominated by retrieval-incomplete questions (43/470) and
assistant turns longer than the expanded budget (3/470).

### Qdrant span-vector ablation (diagnostic subset, 30 samples / 60 questions)

Earlier 30-sample diagnostic on local Qdrant (`SPAN_VECTOR_BACKEND=qdrant`,
`SPAN_INDEX_SYNC_MODE=background`):

| Mode | Records/s | Complete returned@5 | P50 / P95 ms |
| --- | ---: | ---: | ---: |
| Span vectors disabled (default) | 76.1 | 0.90 | 104.2 / 151.0 |
| Span vectors enabled | 12.9 | 0.90 | 121.0 / 187.3 |

Enabling Qdrant span vectors adds inline child-span embedding/upsert cost and did not
improve complete returned-evidence coverage on this subset, so span vectors remain
**disabled by default**. This is a diagnostic ablation, not a full-dataset certification.

### LoCoMo multi-hop retrieval (honest gap)

Full clean baseline (`6965dc8`) LoCoMo remains: R@5 0.6117, multi-hop R@5 0.3706,
complete evidence@5 0.5682, P95 75.6 ms, ingestion 243.7 rec/s. Targets (engineering
gate R@5 >= 0.85, multi-hop >= 0.75, P95 <= 50 ms, ingestion >= 250 rec/s; complete-evidence
regression guard evidence@5 >= 0.80 and session@5 >= 0.85) remain **UNMET**.

Experiments on sample 0 (199 questions, baseline R@5 0.6144 / multi-hop 0.3683):

- Bounded facet expansion with main-score preservation improved cutoff 10/20 candidate
  recall slightly (R@10 0.6828 -> 0.6854, R@20 0.7292 -> 0.7318) but did not change top-5
  evidence recall, so it remains opt-in (`enable_facet_expansion=False` default) rather
  than a claimed top-5 fix.
- Aggregation-only session diversification raised sample-0 multi-hop R@5 to 0.3763 but
  lowered overall R@5 to 0.6105 and was reverted.
- Increasing reranker candidate depth globally or raising pair tokens improved single-hop
  recall but did not improve multi-hop top-5 recall and inflated latency; it was not
  adopted as a blind global budget increase.

LoCoMo multi-hop candidate generation still needs a query-decomposition/entity-aspect
retrieval strategy beyond bounded lexical/dense fusion; it remains an explicit FAIL.

## Validation

- `tests/test_phase83_retrieval_quality.py`: 6 tests passed (role-aware user evidence,
  assistant-intent ordering, singular/plural term matching, oversized-message fallback,
  budget-bound helper, legacy non-conversation span path).
- Existing retrieval/hierarchy/excerpt/span regression suites: 70 tests passed across
  `test_phase31/33/35/37/40/47/63/81`.
- Artifact lineage and provenance remain in each benchmark JSON; QA/judge LLM metrics stay
  BLOCKED (no credentials), not fabricated.
