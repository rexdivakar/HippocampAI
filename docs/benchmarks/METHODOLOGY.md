# Benchmark Methodology and Evaluation Status

This page is the methodology reference for the public benchmark publication in
[docs/benchmarks.md](../benchmarks.md). It records what was measured, how each
dataset was adapted, what remains unevaluated or blocked, and how to reproduce
the published artifacts. **All published full-dataset quality metrics are
retrieval-only adapted-protocol measurements and are not end-to-end answer
accuracy.**

The same information is available in machine-readable form through
[`bench/benchmark_manifest.json`](../../bench/benchmark_manifest.json),
[`docs/assets/charts/manifest.json`](../assets/charts/manifest.json) and the
accompanying CSV tables under [`docs/assets/charts/data/`](../assets/charts/data/).

## Categories A–E

| Category | Scope | Publication treatment |
| --- | --- | --- |
| **A — Controlled baselines** | BM25 sparse controls on the same datasets, commit and retrieval-only adapted protocol | Separate track, never merged into one leaderboard with native engine rows; lexical-only ingestion is labelled separately |
| **B — Native retrieval** | HippocampAI native engine on full LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus | Retrieval-only adapted full-dataset retrieval evaluation at clean commit `08cf295`; failures and unmet targets reported verbatim |
| **C — Official QA (answer/judge)** | Official end-to-end answer generation, abstention and judge scoring | **BLOCKED** in this environment — no QA accuracy rows, scores or pass claims |
| **D — Load and scale** | Local async REST API load tiers 1K/10K/100K and blocked 1M/10M tiers | Standalone local campaign dated 2026-12-29; 100K uses synthetic Qdrant vectors and is **read-scale only**; 1M/10M are unavailable and never fabricated or zero-filled |
| **E — Diagnostics and standalone follow-ups** | MemoryAgentBench Conflict Resolution retrieval diagnostic and performance optimization/ablation runs on separate clean commits | Standalone commits are shown separately and not pooled with the `08cf295` comparison; rejected ablation excluded from the evolution chart; QA stays blocked |

## Dataset pins and checksums

Dataset revisions/checksums are pinned in
[`bench/comparison-lock.json`](../../bench/comparison-lock.json) and rechecked in
CI together with each report's provenance. Datasets are **not** committed to
this repository; the artifact provenance records the revision, checksum and
source URL used for each run.

| Dataset | Source / license | Pin recorded in comparison lock | Published protocol |
| --- | --- | --- | --- |
| **LongMemEval-S** (`longmemeval`) | `xiaowu0162/LongMemEval` cleaned, MIT | Revision `98d7416c24c778c2fee6e6f3006e7a073259d48f`; report SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` | Full 500 questions; session ingestion (23,867 records) for native and BM25 control; 470 questions carry retrieval gold evidence, 30 abstention questions are excluded from retrieval gold evidence and reserved for QA |
| **LoCoMo** (`locomo`) | `snap-research/locomo`, CC BY-NC 4.0 (non-commercial research use) | Revision `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`; report SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` | 10 conversations / 1,986 QA; turn ingestion (5,882 records); 1,973 evidence-scored questions; category labels `1=multi_hop`, `2=temporal`, `3=open_domain`, `4=single_hop`, `5=adversarial`; image captions preserved |
| **BEIR SciFact** (`beir_scifact`) | BEIR SciFact, dataset-specific upstream license | Locked archive SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`; report per-file SHA-256 recorded for `corpus.jsonl`, `queries.jsonl`, `test.tsv` | 5,183 documents / 300 test queries; adapted memory-engine ingestion for native engine and document ingestion for BM25 control; tested at shared depth `k=10` |
| **BEIR NFCorpus** (`beir_nfcorpus`) | BEIR NFCorpus, dataset-specific upstream license | Locked archive SHA-256 `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`; report per-file SHA-256 recorded | 3,633 documents / 323 test queries; adapted ingestion; informational dataset with no relaxed gate |
| **MemoryAgentBench Conflict Resolution** (`memoryagentbench`) | `ai-hyz/MemoryAgentBench`, MIT | `huggingface:ai-hyz/MemoryAgentBench@7ea066982b140a19337e17e60d45d4076e042faf`; report file SHA-256 `24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45` | 8 rows / 800 questions; **retrieval-only diagnostic**; upstream exports contain no per-chunk gold evidence labels so retrieval evidence metrics are `unevaluated`; official QA accuracy is blocked |
| **Embedding model** | `BAAI/bge-small-en-v1.5` | Revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | Used for primary and standalone retrieval runs; cross-encoder reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` used by the native engine |

LongMemEval-M is **not** pinned or available in the comparison lock; no
substitute dataset or score is claimed.

## Protocol verification and adaptations

The benchmark harness lives under [`bench/eval/`](../../bench/eval). Reports
separate retrieval metrics from QA metrics and label every result with
`result_label=adapted` and its fairness track. The following distinctions are
deliberate and must remain visible when reading the numbers.

### LongMemEval-S

- **Official methodology:** QA autoevaluation with task-aware judge templates
  and separate abstention scoring. Requires an answer/judge LLM.
- **Published adaptation:** retrieval-only (`--no-qa`), session ingestion
  (one memory record per session), shared-depth ranking protocol: a single
  retrieval request at `requested_k=20` produces Recall@1/5/10/20 by slicing the
  same ranking, not independent k-specific requests. Mean context tokens are
  measured from a bounded context pack using the engine tokenizer; token budget
  configurations are recorded as `[512, 1024, 2048, 4096, 8192]`.
- **What is not claimed:** QA accuracy, abstention accuracy, official
  LongMemEval leaderboard status or LongMemEval-M scores.

### LoCoMo

- **Official methodology:** QA evaluation with deterministic category scoring
  (including adversarial no-information phrasing). Requires an answer/judge
  LLM.
- **Published adaptation:** retrieval-only (`--no-qa`), turn ingestion
  (5,882 records), shared-depth ranking at `requested_k=20`. Retrieval evidence
  uses `dia_id`; multi-hop and session coverage are reported separately.
- **What is not claimed:** official QA accuracy or leaderboard position.
  Dataset license is CC BY-NC 4.0 and datasets are not redistributed here.

### BEIR SciFact and NFCorpus

- **Official methodology:** BEIR IR evaluation over `corpus.jsonl`,
  `queries.jsonl` and `qrels/test.tsv` (`nDCG@10` and Recall cutoffs).
- **Published adaptation:** native HippocampAI runs adapt document ingestion
  through the memory engine and are labelled `adapted`; the BM25 sparse control
  is an in-process raw-record lexical control implemented in this repository,
  not an official BEIR submission/evaluator. Reported scores are not official
  BEIR/MTEB leaderboard results.

### MemoryAgentBench Conflict Resolution

- **Official methodology:** inject-once/query-many competency evaluation using
  QA accuracy.
- **Published diagnostic:** full Conflict Resolution competency is ingested and
  queried retrieval-only (`diagnostic_ablation`). Upstream exports lack
  per-chunk gold evidence labels, so retrieval evidence metrics are explicitly
  `unevaluated`; only latency, context-token count, ingestion and failure
  counts are reported as diagnostics. Accurate Retrieval, Long-Range
  Understanding and Test-Time Learning remain blocked by local compute budget;
  QA accuracy remains blocked without a judge LLM.

## Provenance recorded per artifact

Each machine-readable report and the publication manifest/CSV record:

- engine package version and clean Git commit (`dirty=false`) and timestamp;
- dataset name, source, revision/checksum and per-file SHA-256 where applicable;
- hardware/OS (`Apple M2 Pro`, 10 cores, 16 GB, macOS 15.8.4 arm64), Python
  version and dependency versions;
- embedding model/revision and reranker model; LLM provider is `none` for every
  published retrieval run;
- Qdrant server version `1.20.4`, `qdrant-client` `1.21.0`, SQLite `3.53.1`
  via the Python 3.13.17 stdlib runtime and local cache mode (PostgreSQL is not
  used in primary runs; SQLite version is not embedded inside each report and
  is recorded from the same benchmark runtime);
- retrieval configuration, shared-depth protocol and requested `k`, cutoffs,
  token budgets, question/sample counts, ingestion mode/batch size and failure
  counts;
- 95% percentile bootstrap confidence intervals, two independent clean-state
  runs for LongMemEval-S and LoCoMo, and per-question raw artifacts (compressed
  `.raw.json.gz` plus metric summaries);
- exact sanitized commands with local paths replaced by `$DATA_DIR`, `$OUT_DIR`,
  `$REPO` and `$TMP` placeholders; no secrets or absolute local paths are
  included in generated publication assets.

### Standalone performance follow-up provenance

The standalone optimization runs were measured on separate clean commits and
are **not** combined with the `08cf295` full-dataset comparison:

| Run | Authoritative report commit | Dirty | Notes |
| --- | --- | --- | --- |
| LongMemEval-S optimized default | `db2cfe0cdebd56454905123683bc17c13758590b` | false | Equivalent default retrieval config; same 500 questions and 470 retrieval-scored questions |
| LoCoMo optimized default | `76e4c1cb97f4c5244acfc7a8285af960a5450ce6` | false | Equivalent default retrieval config; same 10 conversations / 1,986 QA |
| LongMemEval-S fast-ceiling-64 ablation | `533b8ac2f70e5e61e67452bcb698781c335404fc` | false | Rejected as default because required quality gates regressed; opt-in only; excluded from evolution charts |

Earlier narrative references (`a0fb14e` and `3e28666`) were development
snapshots on the same workstream and do not match the clean full-run report
commits above. The clean run report provenance is authoritative. The copied
raw/metrics artifacts have local paths and branch metadata replaced
with placeholders/omitted values; metric values are unchanged.

### Load/scale tier provenance

The local load-tier campaign is dated 2026-12-29 and is associated with merge
commit `2f788b8e743744593ffcab4125f1e6caba6f481d`. Tier JSON artifacts record
date, environment, generator versions, seed mode and scenario results but do
not embed a Git commit or dirty flag; this limitation is disclosed rather than
silently treating the tiers as same-commit retrieval results. 1K/10K tiers use
the production SDK batch ingestion path; 100K uses deterministic synthetic
Qdrant vectors uploaded directly and measures read scale/cache/recovery only
(not ingestion or model quality). 1M/10M tiers are blocked/unavailable with no
metrics or zero placeholders.

## Competitor comparison methodology and status

Competitor engine rows are **not** published because no verified matched-protocol
run was executable in this environment. Unavailable competitors appear only in
the methodology/status table (and its CSV) — never as zero, missing or synthetic
chart bars.

| Competitor | Status | Why no score is published |
| --- | --- | --- |
| Mem0 | BLOCKED | No verified local adapter run; optional package/API configuration unavailable |
| Zep | BLOCKED | Hosted service credentials unavailable; not approximated by Graphiti OSS |
| Graphiti | BLOCKED | Requires isolated Neo4j, `graphiti-core` and configured providers; adapter unverified |
| Letta | BLOCKED | Optional Letta/MemGPT adapter/runtime unavailable locally |
| MemOS | BLOCKED | Optional MemOS package/adapter unavailable locally |
| Cognee | BLOCKED | Requires configured providers and graph/vector services; dependencies unavailable |
| Supermemory | BLOCKED | Official SDK/API configuration and credentials unavailable |

A future measured competitor row requires a verified adapter, pinned package
and service versions, matched dataset/revision, ingestion mode, embedding and
reranker models, top-k, token budget, hardware and clean-commit provenance.

## Failure and unmet-target disclosure

All gate outcomes are generated verbatim from
[`bench/eval/quality_gates.json`](../../bench/eval/quality_gates.json) — no
threshold was weakened or removed. Known unmet results in the current primary
evaluation include LongMemEval engineering targets (Recall@5, complete session
coverage@5, P95 latency and ingestion), LoCoMo full/engineering quality targets
(Recall@5, multi-hop Recall@5, complete evidence and session coverage) and
LongMemEval performance ingestion; LoCoMo P95 latency and ingestion targets
pass in the primary run. The 100K synthetic load tier's cold unique-query P95
exceeded its 300 ms k6 threshold (176 failed latency checks, exit code 99),
which is recorded in the table and CSV. Every FAIL, BLOCKED and `unevaluated`
status is discoverable in [docs/benchmarks.md](../benchmarks.md).

## Reproducing published results

Use disposable local Qdrant storage, SQLite state and prefixed collections;
never point benchmark runs at production data. The sanitized exact commands (including the harness's required raw evaluation-class enum)
are in [`docs/benchmarks/full-dataset-eval/commands.json`](full-dataset-eval/commands.json).
Representative commands omit that enum for readability:

```bash
# LongMemEval-S full retrieval (session ingestion)
python -m bench.eval.run_eval \
  --dataset longmemeval --path "$DATA_DIR/longmemeval.json" \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/longmemeval"

# LoCoMo full retrieval (turn ingestion)
python -m bench.eval.run_eval \
  --dataset locomo --path "$DATA_DIR/locomo.json" \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode turn --ingest-batch-size 128 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/locomo"

# BEIR SciFact adapted native ingestion and controlled BM25
python -m bench.eval.run_beir \
  --path "$DATA_DIR/scifact" --engine hippocampai --split test \
  --cutoffs 1,5,10,20 --k 10 --stats-samples 1000 \
  --result-label adapted --fairness-track B_native_memory_engine \
  --output "$OUT_DIR/beir_scifact"

python -m bench.eval.run_beir \
  --path "$DATA_DIR/scifact" --engine bm25_sparse --split test \
  --cutoffs 1,5,10,20 --k 10 --stats-samples 1000 \
  --result-label adapted --fairness-track A_controlled_retrieval \
  --output "$OUT_DIR/beir_scifact_bm25"
```

The publication is deterministic: `python -m bench.generate_readme_charts --check`
validates that charts, CSV data and marked Markdown tables match the machine
readable artifacts and manifest provenance; `--update-docs` regenerates them.
