# Quality evaluation and benchmark certification

HippocampAI's benchmark harness lives in `bench/eval/`. It evaluates retrieval
quality and optional end-to-end QA on **actual benchmark datasets** and writes
machine-readable evidence with provenance, failure accounting, confidence
intervals and protocol labels. Synthetic fixtures exist only for unit tests and
CI plumbing and are **not** published benchmark results.

Latest measured actual-dataset results, 95% confidence intervals, repeated-run
variability, raw artifacts and honest blocked items:
[`docs/PHASE92_BENCHMARK_EVALUATION.md`](PHASE92_BENCHMARK_EVALUATION.md),
[`docs/benchmarks/phase92-benchmarks/README.md`](../../benchmarks/full-dataset-eval/README.md)
and [`docs/benchmarks.md`](BENCHMARKS_PAGE_LEGACY.md) (Phase 86/62–70/26 artifacts remain
historical under [`docs/benchmarks/`](../../benchmarks)).

## What is measured

### Retrieval-only metrics

These require annotated gold evidence and never claim answer correctness:

| Metric | Meaning |
| --- | --- |
| `recall_at_1/5/10/20`, `recall_at_k` | Fraction of annotated evidence messages (or turns) represented by retrieved memories at each cutoff. Deduplicated memories are mapped back to every source message they represent. |
| `hit_at_k` | Whether any gold evidence was retrieved. |
| `precision_at_k` | Relevant retrieved slots divided by `k`; missing slots count as misses. |
| `mrr` | Reciprocal rank of first relevant memory at configured `k`. |
| `ndcg_at_k`, `ndcg_at_<cutoff>` | Binary nDCG at each cutoff. |
| `map_at_<cutoff>` | Mean average precision at cutoff. |
| `complete_evidence_coverage_at_<cutoff>` | Fraction of questions for which **all** annotated evidence was retrieved. |
| `session_recall_at_<cutoff>` | Fraction of gold answer sessions represented in retrieved memories (LongMemEval/LoCoMo). |
| `complete_session_coverage_at_<cutoff>` | Fraction of questions with **all** gold sessions covered within the cutoff (multi-session evidence coverage). |
| `mean_context_tokens` | Approximate tokens (`chars // 4`) in the answer context built from the configured top-`k` retrieved memories; larger cutoffs used for Recall@20 do not inflate this budget. |
| `latency_p50_ms`, `latency_p95_ms` | Per-query retrieval latency, including first-query-per-synthetic-user overhead measured by the harness. |

`context_tokens`, raw per-question retrieved IDs, predictions, errors and
latency are stored in the report JSON/CSV. Bootstrap confidence intervals
(`--stats-samples`, `--confidence`, `--seed`) cover headline metrics overall and
per category.

### End-to-end QA metrics (optional, requires an answer/judge LLM)

- `qa_accuracy`, `qa_answerable_accuracy`, `qa_abstention_accuracy`,
  `qa_task_averaged_accuracy`, `qa_mean_score` (LoCoMo deterministic F1),
  `qa_unevaluated_questions`.
- LongMemEval uses the official task-aware judge templates and abstention
  prompt; abstention questions (`*_abs`) are excluded from retrieval gold
  evidence and scored separately from answerable questions.
- LoCoMo uses the official deterministic category scoring:
  `1=multi_hop`, `2=temporal`, `3=open_domain`, `4=single_hop`, `5=adversarial`.
  Adversarial answers require the official no-information phrasing.
- Provider/answer failures are recorded as failures/unevaluated, never silently
  converted to zero accuracy. Retrieval metrics and QA accuracy are separate.

## Datasets and labels

Loaders read official local dataset files; no network downloads happen inside
the harness. License/source metadata and SHA-256 checksums are embedded in every
report provenance block.

| Dataset | Source / license | Protocol notes |
| --- | --- | --- |
| **LongMemEval-S** (`longmemeval`) | `xiaowu0162/LongMemEval` cleaned, MIT | Full 500-question file supported. Retrieval supports turn-mode (one record per turn) and session-mode (one record per session) adaptations. Turn-level evidence uses `has_answer`; session-level uses `answer_session_ids`; abstention questions carry no retrieval gold evidence. |
| **LoCoMo** (`locomo`) | `snap-research/locomo`, CC BY-NC 4.0 | 10 conversations / 1,986 QA supported. Image captions preserved. Retrieval evidence uses `dia_id`; session coverage maps evidence to sessions. Non-commercial use; opt-in only. |
| **MemoryAgentBench** (`memoryagentbench`) | `ai-hyz/MemoryAgentBench`, MIT | JSON/JSONL/Parquet rows with long `context`, parallel `questions`/`answers`, JSON-encoded or native list/dict cells. No per-chunk evidence annotations; QA accuracy is the intended competency metric. Phase 92 runs the full Conflict Resolution competency retrieval-only as a diagnostic (`diagnostic_ablation`); retrieval evidence metrics are unevaluated and QA/other competencies remain blocked. |
| **BEIR local export** (`bench.eval.run_beir`) | Dataset-specific BEIR license | Reads `corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`. Actual SciFact (5,183 docs/300 q) and Phase 92 additional NFCorpus (3,633 docs/323 test q) adapted memory-engine results are published with pinned zip SHA-256; the runner is labelled an adaptation for memory adapters, not an official leaderboard evaluator. |
| **RULER-style export** (`ruler`) | `NVIDIA/RULER`, Apache-2.0 | Deterministic chunked ingestion + question evaluation adaptation; no official RULER score is claimed without a configured answer LLM and upstream task scoring. |
| **Synthetic fixture** (`synthetic`) | Bundled test only | Unit/CI plumbing fixture, explicitly **not a published benchmark score**. |

LOCOMO's integer category mapping is not stable across third-party releases; the
loader defaults to the official upstream evaluation encoding above. Override
with `LocomoDataset(path, category_map=...)` if your file differs.

## Fairness tracks and honesty labels

Never merge these into a single leaderboard:

- **Track A — controlled retrieval:** same raw records, embedding model,
  hardware/settings, one record per source unit, no extraction/graph/reranking.
  Local baselines: `bm25_sparse`, `dense_qdrant` (in-memory Qdrant cosine),
  `dense_sparse_hybrid` (normalized weighted fusion), `raw_history`,
  `no_memory`.
- **Track B — native memory engines:** real engine ingestion/lifecycle behavior
  (`hippocampai`, optional `mem0`, `langgraph`, `zep`); includes native
  categorization, dedupe, graph/extraction and deployment differences.
- **Track C — end-to-end agent QA:** common answer model with grounding,
  abstention, context tokens, latency and cost. Locally blocked without LLM
  credentials; retrieval-only runs must not be presented as Track C results.

Every report carries `result_label` in `official|adapted|synthetic|preliminary|unspecified`
and `fairness_track`. Current published results are **adapted retrieval-only**
protocols unless explicitly marked otherwise. Reports also include commit/branch/dirty
state, timestamp, dataset checksum/license/source, model/package versions,
hardware, environment knobs, engine settings, timeout/warmup policy, failure
counts, raw measurements and bootstrap intervals.

Phase 92 publication is driven by one canonical manifest
(`bench/benchmark_manifest.json`) generating charts and marked markdown tables
via `python -m bench.generate_readme_charts --update-docs`; CI runs
`python -m bench.generate_readme_charts --check` and fails stale charts/tables.
`bench/comparison-lock.json` pins LongMemEval-S, LoCoMo, embedding and BEIR
SciFact/NFCorpus/MemoryAgentBench revisions/checksums. See
[`PHASE92_BENCHMARK_EVALUATION.md`](PHASE92_BENCHMARK_EVALUATION.md) for
two-run variability, CIs, commands, raw checksums and blocked items.

## Running actual benchmark evaluations

Use disposable local Qdrant/SQLite/state paths and prefixed collections; never
run against production data.

### LongMemEval-S full retrieval

```bash
python -m bench.eval.run_eval \
  --dataset longmemeval --path /data/longmemeval_s_cleaned.json \
  --engine hippocampai --no-qa \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output reports/longmemeval_full_engine
```

Use `--engine bm25_sparse --fairness-track A_controlled_retrieval` for the
matched controlled sparse baseline under the same ingestion mode. `--ingest-mode turn`
evaluates per-turn records; it is a different adaptation and must stay on a
separate board.

### LoCoMo full retrieval

```bash
python -m bench.eval.run_eval \
  --dataset locomo --path /data/locomo10.json \
  --engine hippocampai --no-qa \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode turn --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output reports/locomo_full_engine
```

Without `--no-qa`, configure an answer/judge LLM (for example OpenAI/Anthropic/
Groq/local provider) to run official answer-generation and abstention scoring.
Explicit QA runs fail with exit code 2 if no model/judge is available; pass
`--no-qa` for retrieval-only evaluation. Gates support exact engine,
ingest mode, dataset SHA-256, minimum sample/question counts and full-scope
validation (`bench/eval/check_gates.py`).

Context token accounting uses the engine tokenizer (`embedder.model.tokenizer`)
when available and falls back to the documented `chars // 4` estimate only for
adapters that do not expose one. Long-memory retrieval excerpts are bounded by
`RETRIEVAL_EXCERPT_MAX_CHARS` (default 1,800) with full text preserved in
storage.

### BEIR SciFact

```bash
# Corpus + queries + qrels from the pinned SciFact archive; see phase doc checksum.
python -m bench.eval.run_beir \
  --path /data/scifact --engine dense_qdrant --split test \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --result-label adapted --fairness-track A_controlled_retrieval \
  --output reports/beir_scifact_dense
```

### MemoryAgentBench / RULER

```bash
python -m bench.eval.run_eval --dataset memoryagentbench \
  --path /data/mab.parquet --source factconsolidation_sh_6k \
  --engine hippocampai --output reports/mab
python -m bench.eval.run_eval --dataset ruler --path /data/ruler.jsonl \
  --engine hippocampai --no-qa --output reports/ruler
```

### CLI options (excerpt)

| Flag | Default | Notes |
| --- | --- | --- |
| `--dataset` | `synthetic` | `synthetic`, `locomo`, `longmemeval`, `memoryagentbench`, `ruler` |
| `--engine` | `hippocampai` | Native engine or Track A baseline from `bench.eval.engines` |
| `--k` | `10` | Answer/context budget; retrieval automatically uses `max(k, cutoffs)` for cutoff scoring |
| `--cutoffs` | `1,5,10,20` | Comma-separated retrieval cutoffs |
| `--ingest-mode` | `turn` | `turn` or `session` (session maps all turns in a session to one record) |
| `--ingest-batch-size` | `1` | Uses public `MemoryClient.add_memories` when supported |
| `--stats-samples` / `--confidence` / `--seed` | `1000` / `0.95` / `0` | Bootstrap CIs |
| `--query-timeout` | off | Per-query timeout recorded as explicit failure |
| `--result-label` / `--fairness-track` | derived / `unspecified` | Honesty and fairness partitioning |
| `--output` | off | Writes `.json`, `.md`, `.csv`, `.summary.csv` |

## Gates, dashboard and optional suites

```bash
python -m bench.eval.dashboard --input reports/... --output reports/dashboard
python -m bench.eval.check_gates --input reports/report.json \
  --config bench/eval/quality_gates.json --gate <gate-name> --output reports/gate
python -m bench.eval.optional_suites --suite mteb --status-only --output reports/mteb_status
```

- `dashboard.py` writes `dashboard.json`, `dashboard.csv`,
  `dashboard_categories.csv` and `dashboard.md`, keeping track/label/protocol
  boards separate and reporting target attainment without substituting protocols.
- `check_gates.py` enforces provenance, scope (subset rejected for full gates),
  failure limits and metric thresholds; missing required artifacts fail.
- `optional_suites.py` reports blocked status for MTEB, VectorDBBench,
  ANN-Benchmarks, SWE-bench and k6/Locust when external packages/data/tools are
  unavailable; it never fabricates metrics. Load scripts are in `bench/loadtest/`;
  Phase 97 records real local k6 v2.4.0/Locust 2.49.0 isolated 1K/10K/100K
  results under `docs/benchmarks/phase97-load/` (1M/10M blocked).
- `benchmark-gates.yml` CI runs the real BEIR SciFact controlled BM25 gate.

## Programmatic use

```python
from hippocampai import MemoryClient
from hippocampai.config import Config
from bench.eval.datasets import load_dataset
from bench.eval.harness import EvalConfig, EvalHarness

dataset = load_dataset("longmemeval", "/data/longmemeval_s_cleaned.json")
client = MemoryClient(config=Config(), llm_provider="none", allow_cloud=False)
report = EvalHarness(client, engine_name="hippocampai").run(
    dataset,
    EvalConfig(
        k=10,
        do_qa=False,
        cutoffs=(1, 5, 10, 20),
        ingest_mode="session",
        ingest_batch_size=128,
        result_label="adapted",
        fairness_track="B_native_memory_engine",
    ),
)
print(report.to_markdown())
```

## See also

- [Phase 26 benchmark certification](../phases/PHASE26_BENCHMARK_CERTIFICATION.md)
- [Benchmarks](BENCHMARKS_PAGE_LEGACY.md)
- [Providers](../../PROVIDERS.md) — configuring the optional answer/judge LLM
- [Gap register](GAP_REGISTER.md)

### Phase 32 evidence accounting additions

Each retrieval report now separates:

- **Document recall** — expected memory/document IDs retrieved.
- **Turn evidence recall** (`recall_at_k`/`turn_recall_at_k`) — gold source turns
  mapped to retrieved documents.
- **Returned-span evidence recall** (`returned_evidence_recall_at_k`,
  `complete_returned_evidence_coverage_at_k`) — requires the exact gold source
  text to appear inside the returned memory excerpt for that source's memory ID.
  A retrieved document whose excerpt excluded gold evidence receives no
  returned-span credit.
- **Session recall/complete session coverage** — unchanged.
- **Evidence coverage under answer token budgets** — `by_token_budget` and
  per-question `token_budget_coverage` for the configured budgets (default
  `512,1024,2048,4096,8192`, override with `--token-budgets`). Context is filled
  greedily in rank order without exceeding the budget.
- **QA accuracy/abstention** — remains separately reported (`qa_accuracy`,
  `qa_answerable_accuracy`, `qa_abstention_accuracy`, `qa_mean_score`).

Per-question `evidence_spans` records exact character offsets for source turns
in the ingested memory text and in the returned excerpt (`offset_unit:
character`, `offset_basis`, `in_retrieved_document`, `in_returned_excerpt`).

Token accounting resolves `--answer-tokenizer-model` (explicit load/encode
failure raises; no silent estimate), then the engine embedding tokenizer, then a
declared `chars_div_4_estimate`. Provenance records
`context_token_counting`, `context_tokenizer.method/model/estimated` and the
configured environment knobs.

### Phase 32 reranker deadlines

`Reranker` executes model load/inference in a bounded worker pool and waits only
until the request deadline/queue budget; timed-out CPU work keeps its concurrency
slot until completion (bounded abandoned work), returns `RerankTimeoutError` to
the caller, and retriever records `rerank_skipped=deadline_timeout` with
calibrated pre-rerank fallback. `stats()` exposes `timeouts`, `abandoned` and
`inflight`.

### Phase 33 hierarchy/indexing notes

Every stored memory carries an additive `hierarchy` descriptor (`Memory.hierarchy`,
payload key `hierarchy`): memory root node, session parent node, exact
character-offset turn/chunk spans with slice SHA-256, layer/graph links and a
`content_indexing` policy describing retained full text vs bounded dense/graph
windowing. Recall of long memories selects the most relevant hierarchy span and
expands adjacent spans only within `RETRIEVAL_EXCERPT_MAX_CHARS`; invalid or
legacy descriptors fall back to the query-window excerpt. Existing payloads can
be backfilled idempotently with `MemoryClient.backfill_hierarchy()` (paginated;
dry-run supported). Evaluation evidence spans record exact character offsets in
both source memory and returned excerpt, so returned-evidence metrics reflect
the actual excerpt contents.
### Phase 35 evaluation notes

Retrieval latency profiling found inverted Qdrant payload hydration, duplicated
raw text/hierarchy in lexical snapshots, cross-tenant FTS ranking and
per-candidate excerpting. Harness reports now include per-question retrieval
profile / rerank diagnostics (`mean_rerank_pairs`, `mean_rerank_calls`,
`rerank_skipped_questions`) and provenance records `TOP_K_QDRANT`,
`RERANK_BALANCED_MAX_CANDIDATES`, `RERANK_MAX_PAIR_TOKENS`,
`RERANK_MAX_QUERY_CHARS`, `RERANK_DEADLINE_MS`, `RERANK_DEVICE`,
`RERANK_GATING`, weights and `ENABLE_TELEMETRY`. Phase 35 preliminary full
runs are stored under `docs/benchmarks/phase35-certification/` and summarized in
`docs/PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md`, including the
honest LoCoMo recall/latency tradeoff and returned-span evidence gaps.
