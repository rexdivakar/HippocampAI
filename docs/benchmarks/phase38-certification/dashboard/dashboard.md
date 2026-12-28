# HippocampAI benchmark certification dashboard

Generated: 2026-12-28T03:11:03.087242+00:00

Reports keep retrieval-only and QA metrics separate. Tracks A/B/C, result labels and protocol adaptations are never merged into a single leaderboard. All values come from measured EvalReport JSON artifacts.

## Reports (separated by fairness track and label)

| Dataset | Engine | Label | Track | Ingest | Subset | Samples/Q | Recall@1 | Recall@5 | Recall@20 | MRR | Complete evidence@5 | Complete session@5 | QA acc | Abstain acc | Tokens | P50/P95 ms | Failed q | Commit | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| longmemeval | hippocampai | preliminary | B_native_memory_engine | session | no | 500/500 | 0.590 | 0.952 | 0.992 | 0.930 | 0.909 | 0.891 | - | - | 3949.9 | 83.5/218.2 | 0 | 9a8714c0a939 | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p38-runs/lme_clean/run.json |
| locomo | hippocampai | preliminary | B_native_memory_engine | turn | no | 10/1986 | 0.416 | 0.610 | 0.681 | 0.551 | 0.567 | 0.796 | - | - | 490.9 | 49.8/61.2 | 0 | 9a8714c0a939 | /private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/p38-runs/locomo_clean/run.json |

## Leaderboards (never merged across tracks/labels/adaptations)

### locomo | B_native_memory_engine | preliminary | turn | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.610 | 0.681 | 0.567 | 0.796 | - | 49.8/61.2 | 0 |

### longmemeval | B_native_memory_engine | preliminary | session | full | max_samples=None | max_questions=None

_Separate board per fairness track/label/adaptation; never combined._

| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hippocampai | 0.952 | 0.992 | 0.909 | 0.891 | - | 83.5/218.2 | 0 |

## Target attainment (full LongMemEval official/adapted only)

| Target | Actual | Status | Evidence / reason |
| --- | --- | --- | --- |
| LongMemEval full Recall@5 >= 90% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |
| LongMemEval full Recall@20 >= 97% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |
| LongMemEval complete multi-session coverage@5 >= 90% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |
| LongMemEval complete multi-session coverage@20 >= 90% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |
| LongMemEval complete evidence coverage@5 >= 90% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |
| LongMemEval complete evidence coverage@20 >= 90% | - | NOT_MEASURED | Requires a full LongMemEval run labelled official/adapted (no subset fallback). |

## Tracked targets not measured by EvalReport artifacts

- Fast P95 <= 30 ms (dedicated profile latency artifact required)
- Balanced P95 <= 100 ms (dedicated profile latency artifact required)
- Deep P95 <= 300 ms (dedicated profile latency artifact required)
- Research P95 <= 200 ms stretch (dedicated profile latency artifact required)
- Batch ingestion >= 5x baseline and >= 100 records/s (sweep/ablation artifact required)
- >=70% fewer cross-encoder updates (ablation artifact required)
- >=50% fewer DB calls/write (instrumented artifact required)
- >=50% context-token reduction (paired context-assembly ablation required)
- Zero cross-tenant leakage / deleted-memory resurrection / protected evidence loss (security suite evidence)
