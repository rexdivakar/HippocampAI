# Evaluation Harness Guide

HippocampAI's benchmark harness lives in `bench/eval/`. It evaluates retrieval
quality and optional end-to-end QA on actual benchmark datasets and writes
machine-readable reports with provenance, failure accounting, confidence
intervals and protocol labels. Synthetic fixtures exist only for unit tests and
CI plumbing and are **not** published benchmark results.

Current published results, charts, CSV data, gate outcomes and blockers are in
[benchmarks.md](benchmarks.md); dataset pins, adaptations, standalone-commit
reconciliation and competitor status are in
[benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md).

## What is measured

### Retrieval-only metrics

These require annotated gold evidence and never claim answer correctness:

| Metric | Meaning |
| --- | --- |
| `recall_at_1/5/10/20`, `recall_at_k` | Fraction of annotated evidence messages/turns represented by retrieved memories at each cutoff; deduplicated memories map back to every source message they represent |
| `hit_at_k` | Whether any gold evidence was retrieved |
| `precision_at_k` | Relevant retrieved slots divided by `k`; missing slots count as misses |
| `mrr` | Reciprocal rank of first relevant memory at configured `k` |
| `ndcg_at_k`, `ndcg_at_<cutoff>` | Binary nDCG at each cutoff |
| `map_at_<cutoff>` | Mean average precision at cutoff |
| `complete_evidence_coverage_at_<cutoff>` | Fraction of questions for which **all** annotated evidence was retrieved |
| `session_recall_at_<cutoff>` | Fraction of gold answer sessions represented in retrieved memories (LongMemEval/LoCoMo) |
| `complete_session_coverage_at_<cutoff>` | Fraction of questions with **all** gold sessions covered within the cutoff |
| `mean_context_tokens` | Tokens in the bounded answer context built from retrieved memories; higher cutoffs used for Recall@20 do not inflate the context budget |
| `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms` | Per-query retrieval latency, including first-query-per-synthetic-user overhead measured by the harness |

Raw per-question retrieved IDs, predictions, errors and latency are stored in
the report JSON/CSV. Bootstrap confidence intervals (`--stats-samples`,
`--confidence`, `--seed`) cover headline metrics and per-category slices.

### End-to-end QA metrics (optional, requires answer/judge LLM)

- `qa_accuracy`, `qa_answerable_accuracy`, `qa_abstention_accuracy`,
  `qa_task_averaged_accuracy`, `qa_mean_score` (LoCoMo deterministic F1),
  `qa_unevaluated_questions`.
- LongMemEval uses task-aware judge templates and abstention prompts;
  abstention questions (`*_abs`) are excluded from retrieval gold evidence and
  scored separately.
- LoCoMo uses deterministic category scoring (`1=multi_hop`, `2=temporal`,
  `3=open_domain`, `4=single_hop`, `5=adversarial`); adversarial answers require
  the official no-information phrasing.
- Provider/answer failures are recorded as failures/unevaluated, never silently
  converted to zero accuracy. Retrieval metrics and QA accuracy stay separate.

All published full-dataset quality results are retrieval-only adapted-protocol
runs (`--no-qa`). Official QA accuracy for LongMemEval/LoCoMo/MemoryAgentBench
is **BLOCKED** in the benchmark environment.

## Datasets and protocol labels

Loaders read local dataset files; no network downloads happen inside the
harness. License/source metadata and SHA-256 checksums are embedded in report
provenance and pinned in [`bench/comparison-lock.json`](../bench/comparison-lock.json).

| Dataset | Source / license | Protocol notes |
| --- | --- | --- |
| **LongMemEval-S** (`longmemeval`) | `xiaowu0162/LongMemEval` cleaned, MIT | Full 500-question file; turn and session ingestion adaptations; retrieval evidence from answer annotations; abstention questions carry no retrieval gold evidence |
| **LoCoMo** (`locomo`) | `snap-research/locomo`, CC BY-NC 4.0 | 10 conversations / 1,986 QA; image captions preserved; evidence uses `dia_id`; non-commercial use and not redistributed |
| **MemoryAgentBench** (`memoryagentbench`) | `ai-hyz/MemoryAgentBench`, MIT | JSON/JSONL/Parquet long-context rows; no per-chunk evidence annotations; QA accuracy is the intended metric; published Conflict Resolution run is a retrieval-only diagnostic with unevaluated retrieval evidence |
| **BEIR local export** (`bench.eval.run_beir`) | Dataset-specific BEIR license | Reads `corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`; SciFact and NFCorpus adapted memory-engine results are labelled adaptations, not official leaderboard submissions |
| **RULER-style export** (`ruler`) | `NVIDIA/RULER`, Apache-2.0 | Chunked ingestion + question evaluation adaptation; no official RULER score claimed without configured answer LLM and upstream scoring |
| **Synthetic fixture** (`synthetic`) | Bundled test only | Unit/CI plumbing only, never a published score |

LoCoMo integer category mapping can differ across third-party releases; the
loader defaults to the official upstream encoding and accepts an override via
`LocomoDataset(path, category_map=...)`.

## Fairness tracks and honesty labels

Never merge these into one leaderboard:

- **Track A — controlled retrieval:** same raw records, embedding model,
  hardware/settings, one record per source unit, no extraction/graph/reranking.
  Controls: `bm25_sparse`, `dense_qdrant`, `dense_sparse_hybrid`, `raw_history`,
  `no_memory`.
- **Track B — native memory engines:** real engine ingestion/lifecycle behavior
  (`hippocampai` and optional competitors where available); includes native
  categorization, dedupe, graph/extraction and deployment differences.
- **Track C — end-to-end agent QA:** common answer model with grounding,
  abstention, context tokens, latency and cost; blocked locally without LLM
  credentials. Retrieval-only runs are not Track C results.

Every report carries `result_label` in `official|adapted|synthetic|preliminary|unspecified`
and a fairness track. Current published results are **adapted retrieval-only**
protocols. Reports also record commit/branch/dirty state, timestamp, dataset
checksum/license/source, model/package versions, hardware, environment knobs,
engine settings, timeout/warmup policy, failure counts, raw measurements and
bootstrap intervals.

The publication is driven by one canonical manifest
(`bench/benchmark_manifest.json`) generating charts, CSV data and marked tables
via `python -m bench.generate_readme_charts --update-docs`; CI runs
`python -m bench.generate_readme_charts --check` to fail stale charts/CSV/tables
or invalid provenance. See [benchmarks/METHODOLOGY.md](benchmarks/METHODOLOGY.md)
for dataset pins, commands, checksums and blocked suites.

## Running actual benchmark evaluations

Use disposable local Qdrant/SQLite/state paths and prefixed collections; never
run against production data.

### LongMemEval-S full retrieval

```bash
python -m bench.eval.run_eval \
  --dataset longmemeval --path "$DATA_DIR/longmemeval.json" \
  --engine hippocampai --no-qa \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/longmemeval_full_engine"
```

Use `--engine bm25_sparse --fairness-track A_controlled_retrieval` for the
matched controlled sparse baseline under the same ingestion mode.
`--ingest-mode turn` evaluates per-turn records as a separate adaptation board.

### LoCoMo full retrieval

```bash
python -m bench.eval.run_eval \
  --dataset locomo --path "$DATA_DIR/locomo.json" \
  --engine hippocampai --no-qa \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode turn --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/locomo_full_engine"
```

Without `--no-qa`, configure an answer/judge LLM (OpenAI/Anthropic/Groq/local
provider) to run official answer generation and abstention scoring. Explicit QA
runs fail with exit code 2 if no model/judge is available. Gates support exact
engine, ingest mode, dataset SHA-256, minimum sample/question counts and
full-scope validation in [`bench/eval/check_gates.py`](../bench/eval/check_gates.py).

Context token accounting uses the engine tokenizer (`embedder.model.tokenizer`)
when available and falls back to the documented `chars // 4` estimate only for
adapters without one. Long-memory retrieval excerpts are bounded by
`RETRIEVAL_EXCERPT_MAX_CHARS` (default 1,800) with full text preserved in
storage.

### BEIR SciFact / NFCorpus

```bash
python -m bench.eval.run_beir \
  --path "$DATA_DIR/scifact" --engine dense_qdrant --split test \
  --cutoffs 1,5,10,20 --stats-samples 1000 \
  --result-label adapted --fairness-track A_controlled_retrieval \
  --output "$OUT_DIR/beir_scifact_dense"

python -m bench.eval.run_beir \
  --path "$DATA_DIR/scifact" --engine hippocampai --split test \
  --cutoffs 1,5,10,20 --k 10 --stats-samples 1000 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/beir_scifact_hippocampai"
```

### Gates and dashboard smoke

[`bench/eval/quality_gates.json`](../bench/eval/quality_gates.json) centralizes
target thresholds; `check_gates.py` reports PASS/FAIL per metric without
weakening thresholds, and gate status artifacts record unmet targets explicitly.
`bench/eval/dashboard.py` can render ad-hoc reports for inspection; published
charts always come from the manifest pipeline.

## Cataloguing provenance and failures

Report provenance includes command argv, non-secret environment, dependency
versions, config SHA-256, dataset revision/checksum, hardware, git commit/dirty,
timestamps and failure counts. Reports are rejected by CI/publication validation
when metrics are non-finite, provenance is missing/dirty or dimensions are
inconsistent. See [benchmarks.md](benchmarks.md) for every published FAIL and
blocked comparison.
