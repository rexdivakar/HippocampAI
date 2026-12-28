# Phase 26 benchmark certification artifacts

Only actual benchmark datasets are published here. Synthetic fixtures and
historical Phase A–F profiling are internal and excluded.

- Narrative and target status: [`../../PHASE26_BENCHMARK_CERTIFICATION.md`](../../archive/phases/PHASE26_BENCHMARK_CERTIFICATION.md)
- Dashboard: [`dashboard.md`](dashboard.md) · [`dashboard.json`](dashboard.json) · [`dashboard.csv`](dashboard.csv) · [`dashboard_categories.csv`](dashboard_categories.csv)
- Per-run reports: `artifacts/<dataset>_<engine>/report.{json,md,csv}` and `report.summary.csv`
- Blocked optional suite statuses: `optional_suite_status/`

Datasets: LongMemEval-S cleaned full 500 questions; LoCoMo all 10
conversations (CC BY-NC 4.0, not committed); BEIR SciFact 5,183 docs / 300 test
queries; MemoryAgentBench conflict-resolution Parquet integration smoke
(actual file, not a scored leaderboard result).

Protocol labels: all published scored rows are `adapted` retrieval-only
protocols (Track A controlled retrieval / Track B native engine kept separate;
Track C end-to-end QA not measured without an answer/judge LLM). Engine
LongMemEval/LoCoMo/MemoryAgentBench reports were captured at `aeeea1c`; context
tokens were recomputed at configured top-k from Qdrant payload texts after the
budget fix (`52e5c2b`, recorded in each report provenance `postprocess` note);
BM25 and BEIR reports were captured at `52e5c2b`.
