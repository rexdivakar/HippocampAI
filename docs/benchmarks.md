# Benchmarks

HippocampAI publishes benchmark evidence only from measured artifacts with
recorded provenance. All full-dataset quality metrics are **retrieval-only
adapted-protocol measurements** and are **not end-to-end answer accuracy**.
Official QA answer/judge accuracy, LongMemEval-M, competitor engine runs,
sparse/late-interaction models and 1M/10M infrastructure tiers are blocked in
this environment; no score is inferred or fabricated. See the
[methodology and provenance reference](benchmarks/METHODOLOGY.md) for dataset
pins, adaptations and limitations.

The publication is deterministic and manifest-driven: source artifacts are
listed in [`bench/benchmark_manifest.json`](../bench/benchmark_manifest.json),
charts and CSV tables live under [`docs/assets/charts/`](assets/charts/), and
[`bench/generate_readme_charts.py`](../bench/generate_readme_charts.py) renders
them and checks marked Markdown tables. CI runs
`python -m bench.generate_readme_charts --check` to fail stale charts, CSV data,
provenance metadata or tables.

## Categories and scope

| Category | Scope | Status in current publication |
| --- | --- | --- |
| **A — Controlled baselines** | Same-commit BM25 sparse controls on the same datasets and adapted retrieval-only protocol | Published; kept separate from native engine rows and never pooled into one leaderboard |
| **B — Native retrieval** | HippocampAI native engine on full LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus | Published full-dataset retrieval evaluation at clean commit `08cf295`; 17 PASS / 13 FAIL gate outcomes reported verbatim |
| **C — Official QA (answer/judge)** | Official end-to-end answer generation, abstention and judge scoring | **BLOCKED** — no QA accuracy scores or pass claims |
| **D — Load and scale** | Local async REST API load tiers at 1K/10K and synthetic 100K read-scale | Published separately as a standalone local campaign dated 2026-12-29; 1M/10M **UNAVAILABLE** (not executed, never zero-filled) |
| **E — Diagnostics and standalone follow-ups** | MemoryAgentBench Conflict Resolution retrieval-only diagnostic; standalone optimization runs and rejected ablation on separate clean commits | Published separately with own commits; not pooled with `08cf295`; QA blocked |

The primary full-dataset artifacts are under
[`docs/benchmarks/full-dataset-eval/`](benchmarks/full-dataset-eval/README.md);
standalone performance artifacts are under
[`docs/benchmarks/standalone-performance/`](benchmarks/standalone-performance/README.md);
local load tiers are under
[`docs/benchmarks/load-scale/`](benchmarks/load-scale/README.md).

## Provenance and recorded fields

Every artifact records engine package version and clean Git commit
(`dirty=false`), timestamp, dataset name/source/revision/checksum (and BEIR
per-file SHA-256), hardware/OS, embedding model/revision, reranker model, LLM
provider (`none`), database versions and mode, retrieval configuration,
shared-depth protocol (`requested_k=20`, cutoffs 1/5/10/20), token budgets
`[512, 1024, 2048, 4096, 8192]`, sample/question counts, ingestion mode and
batch size, failure counts, 95% percentile bootstrap confidence intervals and
repeated clean-state runs where measured. Primary infrastructure used Apple M2
Pro (10 cores, 16 GB, macOS 15.8.4 arm64), Qdrant server 1.20.4,
`qdrant-client` 1.21.0, SQLite 3.53.1 via the Python 3.13.17 stdlib runtime and
local cache mode; PostgreSQL was not used in primary runs. SQLite version is
recorded from the same benchmark runtime rather than embedded in each report.

<!-- BENCHMARK_PROVENANCE_TABLE_START -->
| Scope | Cat. | Commit / dirty / timestamp | Hardware / OS | Models | Databases | Protocol, budgets & counts | Failures | Repeats / uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Category B — native full-dataset retrieval | B | engines HippocampAI native engine: 0.6.1; commits 08cf29576955; dirty false; timestamps 2026-12-29T15:47:05.260787+00:00 → 2026-12-29T16:05:28.494556+00:00 | Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64 | Embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c; reranker cross-encoder/ms-marco-MiniLM-L-6-v2; LLM none | Qdrant server 1.20.4; qdrant-client 1.21.0; SQLite 3.53.1 via Python 3.13.17; local cache | Retrieval-only adapted; shared_depth requested_k=20, cutoffs 1/5/10/20; 500 LongMemEval questions (470 evidence-scored), 1,986 LoCoMo QA (1,973 scored), 300 SciFact queries/5,183 docs, 323 NFCorpus queries/3,633 docs; batch 128; token budgets 512/1024/2048/4096/8192; --no-qa | 0 failed queries / 0 failed samples across all published runs | LongMemEval-S and LoCoMo: 2 clean-state full runs + 95% bootstrap CIs; BEIR/NFCorpus: single full run + 95% CIs |
| Category A — BM25 sparse controls | A | engines BM25 sparse control: 1.0; commits 08cf29576955; dirty false; timestamps 2026-12-29T15:37:53.758301+00:00 → 2026-12-29T15:40:44.666504+00:00 | Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64 | No embedding, reranker or LLM used; pure Python Okapi BM25 k1=1.5 b=0.75 (locked embedding revision recorded in raw harness provenance only) | Not applicable to in-process BM25 adapter (Qdrant/SQLite not used by control) | Same datasets/commit/protocol as native; same question counts; BM25 k1=1.5 b=0.75 raw-record control; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192 | 0 failed queries / 0 failed samples | same-commit single full runs; variability tracked separately for native LME/LoCoMo |
| Category E — MemoryAgentBench CR diagnostic | E | engines BM25 sparse control: 1.0, HippocampAI native engine: 0.6.1; commits 08cf29576955; dirty false; timestamps 2026-12-29T16:07:17.111600+00:00 → 2026-12-29T16:07:32.244507+00:00 | Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64 | Native: embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c + reranker MiniLM-L-6, LLM none; BM25 control: lexical-only (no embeddings/reranker) | Native: Qdrant server 1.20.4; qdrant-client 1.21.0; SQLite 3.53.1; local cache; BM25 control: in-process adapter (no Qdrant/SQLite) | Retrieval-only diagnostic; 8 rows / 800 questions; token budgets 512/1024/2048/4096/8192; --no-qa; gold evidence labels absent upstream; QA BLOCKED | 0 failed queries / 0 failed samples | single diagnostic run |
| Category E — standalone LongMemEval-S optimized default | E | engine 0.6.1; commit db2cfe0cdebd56454905123683bc17c13758590b; dirty false; timestamp 2026-12-29T17:58:06.224625+00:00 | Apple M2 Pro, macOS-15.8.4-arm64-arm-64bit-Mach-O | Embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a; reranker cross-encoder/ms-marco-MiniLM-L-6-v2; LLM none | Qdrant server 1.20.4 (same local service); qdrant-client 1.21.0; SQLite 3.53.1; local cache | Equivalent default retrieval config; session ingestion; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192; optimized default | 0 failed queries / 0 failed samples | single clean-commit standalone run; separate commit, not pooled with 08cf295 |
| Category E — standalone LoCoMo optimized default | E | engine 0.6.1; commit 76e4c1cb97f4c5244acfc7a8285af960a5450ce6; dirty false; timestamp 2026-12-29T18:09:56.764142+00:00 | Apple M2 Pro, macOS-15.8.4-arm64-arm-64bit-Mach-O | Embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a; reranker cross-encoder/ms-marco-MiniLM-L-6-v2; LLM none | Qdrant server 1.20.4 (same local service); qdrant-client 1.21.0; SQLite 3.53.1; local cache | Equivalent default retrieval config; turn ingestion; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192; optimized default | 0 failed queries / 0 failed samples | single clean-commit standalone run; separate commit, not pooled with 08cf295 |
| Category E — standalone LongMemEval-S fast-ceiling-64 ablation (rejected as default) | E | engine 0.6.1; commit 533b8ac2f70e5e61e67452bcb698781c335404fc; dirty false; timestamp 2026-12-29T17:51:02.532177+00:00 | Apple M2 Pro, macOS-15.8.4-arm64-arm-64bit-Mach-O | Embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a; reranker cross-encoder/ms-marco-MiniLM-L-6-v2; LLM none | Qdrant server 1.20.4 (same local service); qdrant-client 1.21.0; SQLite 3.53.1; local cache | Equivalent default retrieval config; session ingestion; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192; rejected opt-in ceiling ablation | 0 failed queries / 0 failed samples | single clean-commit standalone run; separate commit, not pooled with 08cf295 |
| Category D — local load and scale tiers | D | engine 0.6.1; measurement date 2026-12-29; git commit/dirty not embedded in tier artifact; published from merge commit 2f788b8 | Apple M2 Pro (10 cores, 16 GB), platform darwin arm64 (from benchmark report metadata; tier artifacts record platform) | Embedding not applicable to load scenarios (1K/10K production SDK seed; 100K synthetic Qdrant vectors); reranker not used for load scenarios | Qdrant 1.20.4 (local); SQLite local disposable state; local cache; k6 v2.4.0; Locust 2.49.0 | 1K/10K production SDK batch seed + async REST recall/mixed CRUD; 100K synthetic direct-Qdrant read-only scale; 1M/10M unavailable | check failures disclosed per scenario (100K cold 176 failed latency checks, exit code 99; warm 8); Locust failures 0 for mixed/read scenarios | single local tier run per size; not production capacity |
<!-- BENCHMARK_PROVENANCE_TABLE_END -->

[Provenance CSV](assets/charts/data/provenance.csv) · [Exact sanitized commands
and environment](benchmarks/full-dataset-eval/commands.json) · [Dataset lock](../bench/comparison-lock.json)

## Retrieval quality — Category A controls vs Category B native engine

Full-dataset retrieval evaluation at clean commit `08cf295` under the
retrieval-only adapted protocol. Tracks A and B stay separate and are never
pooled; bars are zero-based 0–100% with 95% bootstrap confidence whiskers where
available. Gate targets and every PASS/FAIL outcome are in the
[gates table](#gate-outcomes-and-unmet-targets).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/retrieval-quality-dark.svg">
  <img src="assets/charts/retrieval-quality-light.svg" alt="Grouped bar charts of Recall@5, Recall@10 and Recall@20 (0 to 100 percent) for HippocampAI native engine and BM25 sparse control across LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus." width="760">
</picture>

<!-- BENCHMARK_RETRIEVAL_QUALITY_TABLE_START -->
| Dataset | Engine | Recall@5 [95% CI] | Recall@10 | Recall@20 | nDCG@10 | Protocol |
| --- | --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | 0.9533 [0.9371, 0.9668] | 0.9764 | 0.9935 | 0.9284 | session ingestion · shared depth k=20 |
| LongMemEval-S | BM25 sparse control | 0.9180 [0.8978, 0.9381] | 0.9533 | 0.9809 | 0.8928 | session ingestion · shared depth k=20 |
| LoCoMo | HippocampAI native engine | 0.6178 [0.5976, 0.6371] | 0.6659 | 0.6920 | 0.5632 | turn ingestion · shared depth k=20 |
| LoCoMo | BM25 sparse control | 0.4853 [0.4632, 0.5072] | 0.5640 | 0.6358 | 0.4232 | turn ingestion · shared depth k=20 |
| BEIR SciFact | HippocampAI native engine | 0.7343 [0.6841, 0.7796] | 0.8044 | 0.8602 | 0.6783 | adapted document ingestion |
| BEIR SciFact | BM25 sparse control | 0.7226 [0.6697, 0.7712] | 0.7849 | 0.8259 | 0.6645 | adapted document ingestion |
| BEIR NFCorpus | HippocampAI native engine | 0.1215 [0.0978, 0.1465] | 0.1567 | 0.1812 | 0.3220 | adapted document ingestion |
| BEIR NFCorpus | BM25 sparse control | 0.1204 [0.0946, 0.1448] | 0.1525 | 0.1775 | 0.3107 | adapted document ingestion |
<!-- BENCHMARK_RETRIEVAL_QUALITY_TABLE_END -->

[CSV data](assets/charts/data/retrieval-quality.csv)

## Latency — P50 / P95 / P99 (ms, lower is better)

Per-question retrieval latency on the same primary runs and local conditions.
Each dataset panel has its own zero-based millisecond scale; P95 whiskers are
95% bootstrap confidence intervals where available. Latency depends on hardware
and is not a universal guarantee.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/latency-percentiles-dark.svg">
  <img src="assets/charts/latency-percentiles-light.svg" alt="Grouped bar charts of P50, P95 and P99 retrieval latency in milliseconds for HippocampAI native engine and BM25 sparse control across LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus; lower is better." width="760">
</picture>

<!-- BENCHMARK_LATENCY_TABLE_START -->
| Dataset | Engine | P50 ms | P95 ms [95% CI] | P99 ms | Questions |
| --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | 87.12 | 153.04 [141.38, 165.33] | 197.39 | 500 |
| LongMemEval-S | BM25 sparse control | 8.46 | 9.16 [9.08, 9.23] | 10.51 | 500 |
| LoCoMo | HippocampAI native engine | 33.87 | 48.11 [45.39, 51.77] | 80.01 | 1986 |
| LoCoMo | BM25 sparse control | 4.44 | 5.25 [5.21, 5.30] | 5.61 | 1986 |
| BEIR SciFact | HippocampAI native engine | 54.26 | 72.03 [68.25, 73.95] | 129.74 | 300 |
| BEIR SciFact | BM25 sparse control | 166.19 | 177.66 [174.40, 287.66] | 295.01 | 300 |
| BEIR NFCorpus | HippocampAI native engine | 40.09 | 59.47 [56.75, 101.28] | 142.59 | 323 |
| BEIR NFCorpus | BM25 sparse control | 118.47 | 123.64 [122.64, 124.92] | 135.81 | 323 |
<!-- BENCHMARK_LATENCY_TABLE_END -->

[CSV data](assets/charts/data/latency-percentiles.csv)

## Ingestion — actual memory ingestion vs sparse lexical control

The native engine's actual memory ingestion (embedding, lifecycle, graph and
durable writes) and the BM25 sparse control's raw lexical indexing are shown in
**separate zero-based panels with different linear scales**. Performance targets
are plotted only where defined for the native engine; unmet targets remain FAIL
in the gates table. The 100K synthetic read-scale tier is not ingestion evidence
and appears only in the [scalability section](#load-and-scale-tiers-category-d).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/ingestion-throughput-dark.svg">
  <img src="assets/charts/ingestion-throughput-light.svg" alt="Two zero-based horizontal bar panels: actual native memory ingestion throughput in records per second for four datasets, and separate sparse BM25 lexical indexing throughput on its own larger scale." width="760">
</picture>

<!-- BENCHMARK_INGESTION_TABLE_START -->
| Dataset | Engine | Ingestion mode | Records | Records/sec | Duration s | Failed samples |
| --- | --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | session | 23867 | 79.64 | 299.70 | 0 |
| LongMemEval-S | BM25 sparse control | session | 23867 | 5551.46 | 4.30 | 0 |
| LoCoMo | HippocampAI native engine | turn | 5882 | 259.61 | 22.66 | 0 |
| LoCoMo | BM25 sparse control | turn | 5882 | 211387.88 | 0.03 | 0 |
| BEIR SciFact | HippocampAI native engine | document | 5183 | 37.70 | 137.50 | 0 |
| BEIR SciFact | BM25 sparse control | document | 5183 | 38395.48 | 0.13 | 0 |
| BEIR NFCorpus | HippocampAI native engine | document | 3633 | 37.92 | 95.81 | 0 |
| BEIR NFCorpus | BM25 sparse control | document | 3633 | 37531.14 | 0.10 | 0 |
<!-- BENCHMARK_INGESTION_TABLE_END -->

[CSV data](assets/charts/data/ingestion-throughput.csv)

## Evidence quality — complete evidence, returned evidence, sessions, multi-hop

Bars are zero-based 0–100% for complete evidence@5, complete returned
evidence@5, complete session coverage@5 and LoCoMo multi-hop Recall@5. Missing
metrics are shown as dash/empty and never as zero; MemoryAgentBench retrieval
evidence is `unevaluated` because upstream exports lack per-chunk gold labels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/evidence-quality-dark.svg">
  <img src="assets/charts/evidence-quality-light.svg" alt="Grouped bar charts of complete evidence coverage, complete returned evidence coverage, complete session coverage and LoCoMo multi-hop Recall at 5 (0 to 100 percent) for native engine and BM25 control." width="760">
</picture>

<!-- BENCHMARK_EVIDENCE_TABLE_START -->
| Dataset | Engine | Complete evidence@5 | Complete returned evidence@5 | Complete session@5 | Multi-hop Recall@5 |
| --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | 0.9106 | 0.9085 | 0.8936 | — |
| LongMemEval-S | BM25 sparse control | 0.8511 | 0.8511 | 0.8340 | — |
| LoCoMo | HippocampAI native engine | 0.5743 | 0.5743 | 0.7988 | 0.3705 |
| LoCoMo | BM25 sparse control | 0.4541 | 0.4541 | 0.7628 | 0.1468 |
| BEIR SciFact | HippocampAI native engine | 0.7100 | — | — | — |
| BEIR SciFact | BM25 sparse control | 0.7000 | — | — | — |
| BEIR NFCorpus | HippocampAI native engine | 0.0372 | — | — | — |
| BEIR NFCorpus | BM25 sparse control | 0.0402 | — | — | — |
<!-- BENCHMARK_EVIDENCE_TABLE_END -->

[CSV data](assets/charts/data/evidence-quality.csv)

## Recall@5 vs P95 latency — matched protocols

Scatter of Recall@5 against log-scale P95 latency using matched same-commit,
same-protocol native/BM25 pairs for each dataset. Y is zero-based 0–100%, x is
logarithmic because latency spans 4–250 ms; whiskers are 95% bootstrap CIs where
available. Historical controls and standalone optimization commits are excluded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/recall-latency-pareto-dark.svg">
  <img src="assets/charts/recall-latency-pareto-light.svg" alt="Scatter plot of Recall@5 percent against P95 retrieval latency in milliseconds on a log x-axis for HippocampAI native engine and BM25 sparse control on four datasets using matched protocols." width="760">
</picture>

<!-- BENCHMARK_PARETO_TABLE_START -->
| Dataset | Engine | Recall@5 [95% CI] | P95 ms [95% CI] | Protocol | Commit |
| --- | --- | --- | --- | --- | --- |
| LongMemEval-S | HippocampAI native engine | 0.9533 [0.9371, 0.9668] | 153.04 ms [141.38, 165.33] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| LongMemEval-S | BM25 sparse control | 0.9180 [0.8978, 0.9381] | 9.16 ms [9.08, 9.23] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| LoCoMo | HippocampAI native engine | 0.6178 [0.5976, 0.6371] | 48.11 ms [45.39, 51.77] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| LoCoMo | BM25 sparse control | 0.4853 [0.4632, 0.5072] | 5.25 ms [5.21, 5.30] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| BEIR SciFact | HippocampAI native engine | 0.7343 [0.6841, 0.7796] | 72.03 ms [68.25, 73.95] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| BEIR SciFact | BM25 sparse control | 0.7226 [0.6697, 0.7712] | 177.66 ms [174.40, 287.66] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| BEIR NFCorpus | HippocampAI native engine | 0.1215 [0.0978, 0.1465] | 59.47 ms [56.75, 101.28] | retrieval-only adapted · shared depth k=20 | 08cf295 |
| BEIR NFCorpus | BM25 sparse control | 0.1204 [0.0946, 0.1448] | 123.64 ms [122.64, 124.92] | retrieval-only adapted · shared depth k=20 | 08cf295 |
<!-- BENCHMARK_PARETO_TABLE_END -->

[CSV data](assets/charts/data/recall-latency-pareto.csv)

## Category C — official QA (answer/judge): blocked

Official end-to-end QA accuracy for LongMemEval, LoCoMo and MemoryAgentBench
requires an answer/judge LLM credential or local runtime not configured in the
benchmark environment. All quality metrics on this page are retrieval-only
adapted-protocol results; **no official QA accuracy or abstention score is
claimed**. MemoryAgentBench Conflict Resolution is a retrieval-only diagnostic
with unevaluated retrieval evidence metrics, and its remaining competencies and
QA accuracy remain blocked.

## Load and scale tiers (Category D)

Measured standalone local campaign (2026-12-29, Apple M2 Pro 16 GB, local Qdrant
1.20.4, SQLite, k6 v2.4.0, Locust 2.49.0). 1K/10K tiers seed through the
production SDK batch ingestion path; **100K\* uses deterministic synthetic
Qdrant vectors and measures read scale/cache/recovery only**, not ingestion or
model quality. 1M and 10M are **UNAVAILABLE — not executed** and never shown as
zero or extrapolated.

Tier artifacts record date, environment, generator versions, seed mode and
scenario results but **do not embed a Git commit or dirty flag**; they are
published from merge commit `2f788b8` as standalone load-tier evidence and are
not mixed with the `08cf295` retrieval comparison. The 100K cold unique-query
P95 exceeded the 300 ms k6 threshold (176 failed latency checks, exit code 99);
100K warm had 8 latency-threshold check failures; all scenario failures and
cache hit rates are disclosed below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/scalability-tiers-dark.svg">
  <img src="assets/charts/scalability-tiers-light.svg" alt="Two zero-based bar panels for load tiers 1K, 10K and 100K synthetic read-scale: k6 cold P95 latency in milliseconds with a 300 ms threshold, and k6 warm throughput in requests per second; 1M and 10M shown as unavailable, not zero." width="760">
</picture>

<!-- BENCHMARK_SCALABILITY_TABLE_START -->
| Tier | Status | Seed mode | Records | API workers | k6 cold P95 ms | k6 cold req/s | k6 cold failed checks | k6 warm P95 ms | k6 warm req/s | k6 warm cache hit % | Locust scenario | Locust req/s | Locust failures | Recovery ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1K | MEASURED | sdk | 1000 | 2 | 78.1 | 94.1 | 0 | 12.3 | 270.5 | 99.45 | locust_mixed | 65.6 | 0 | 269.8 |
| 10K | MEASURED | sdk | 10000 | 2 | 95.9 | 89.5 | 0 | 17.0 | 248.1 | 99.36 | locust_mixed | 75.7 | 0 | 256.5 |
| 100K* | MEASURED — synthetic read-scale only | synthetic_qdrant | 100000 | 1 | 566.8 | 17.1 | 176 | 11.0 | 265.3 | 99.70 | locust_read (read-only) | 141.1 | 0 | 264.6 |
| 1M | UNAVAILABLE — not executed | — | — | — | — | — | — | — | — | — | — | — | — | — |
| 10M | UNAVAILABLE — not executed | — | — | — | — | — | — | — | — | — | — | — | — | — |
<!-- BENCHMARK_SCALABILITY_TABLE_END -->

[CSV data](assets/charts/data/scalability-tiers.csv)

## Category E — diagnostics and standalone follow-ups

### MemoryAgentBench Conflict Resolution (retrieval-only diagnostic)

Full Conflict Resolution (8 rows / 800 questions) is ingested and queried
retrieval-only at commit `08cf295`; upstream exports have no per-chunk gold
labels, so retrieval evidence metrics are `unevaluated` and only latency,
context tokens, ingestion and zero failures are reported. QA accuracy and the
remaining MemoryAgentBench competencies are blocked.

<!-- BENCHMARK_DIAGNOSTICS_TABLE_START -->
| Diagnostic run | Engine | Commit | Retrieval metrics | P95 ms | Ingestion rec/s | Context tokens | Failed q/s | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemoryAgentBench Conflict Resolution (8 rows / 800 q) | HippocampAI native engine | 08cf295 | unevaluated (no upstream per-chunk gold evidence labels) | 51.8 | 115.6 | 2883.5 | 0/0 | Retrieval-only diagnostic; QA BLOCKED |
| MemoryAgentBench Conflict Resolution (8 rows / 800 q) | BM25 sparse control | 08cf295 | unevaluated (no upstream per-chunk gold evidence labels) | 29.6 | 38261.0 | 3004.3 | 0/0 | Retrieval-only diagnostic; QA BLOCKED |
<!-- BENCHMARK_DIAGNOSTICS_TABLE_END -->

[CSV data](assets/charts/data/diagnostics.csv)

### Standalone performance follow-ups (separate clean commits)

These runs were measured on different clean commits and are **not pooled** with
the `08cf295` full-dataset comparison. Clean run-report provenance is
authoritative: LongMemEval default `db2cfe0` clean, LoCoMo default `76e4c1cb`
clean, fast-ceiling-64 ablation `533b8ac` clean. Earlier narrative references
`a0fb14e` and `3e28666` were development snapshots and do not match the clean
full-run artifacts; this discrepancy is disclosed rather than silently
combining commits. The fast-ceiling-64 ablation regressed required LongMemEval
quality gates and remains opt-in only; it is excluded from the evolution chart.

<!-- BENCHMARK_STANDALONE_TABLE_START -->
| Run | Commit | Tree | Recall@5 | Complete evidence@5 | P95 ms | Ingestion rec/s | Publication status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LongMemEval-S optimized default | db2cfe0cdebd | clean | 0.9533 | 0.9106 | 143.9 | 100.8 | Separate clean commit; optimized default published separately (not pooled with 08cf295) |
| LoCoMo optimized default | 76e4c1cb97f4 | clean | 0.6120 | 0.5682 | 48.3 | 257.2 | Separate clean commit; optimized default published separately (not pooled with 08cf295) |
| LongMemEval-S fast-ceiling-64 ablation (rejected as default) | 533b8ac2f70e | clean | 0.9441 | 0.8957 | 131.5 | 100.2 | Rejected ablation; opt-in only, excluded from default evolution |
<!-- BENCHMARK_STANDALONE_TABLE_END -->

[CSV data](assets/charts/data/standalone-performance.csv)

### Release 0.6.1 evolution — equivalent default configuration only

Baseline circles show the min–max range of two independent clean-state `08cf295`
runs for the default configuration; optimized diamonds show single clean-commit
standalone runs with equivalent retrieval configuration (same embedding and
re-ranker models, ingestion modes, cutoffs, batch size and token budgets;
collection names excluded). No benchmarks exist on earlier release tags, so no
earlier-version trend is implied; the rejected fast-ceiling ablation is excluded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/release-evolution-dark.svg">
  <img src="assets/charts/release-evolution-light.svg" alt="Three range/dot panels showing equivalent default-configuration evolution within release 0.6.1 for P95 latency, ingestion throughput and Recall@5: baseline 08cf295 two-run ranges versus optimized standalone clean commits." width="760">
</picture>

<!-- BENCHMARK_EVOLUTION_TABLE_START -->
| Metric | LongMemEval-S baseline 08cf295 (two-run mean, range) | LongMemEval-S optimized default (db2cfe0; separate commit) | LoCoMo baseline 08cf295 (two-run mean, range) | LoCoMo optimized default (76e4c1cb; separate commit) |
| --- | --- | --- | --- | --- |
| P95 latency (ms, lower is better) | 140.1 (range 127.1–153.0) | 143.9 | 47.4 (range 46.8–48.1) | 48.3 |
| Ingestion throughput (records/sec, higher is better) | 81.3 (range 79.6–83.0) | 100.8 | 260.9 (range 259.6–262.2) | 257.2 |
| Recall@5 (0–100%, higher is better) | 95.4% (range 95.3%–95.4%) | 95.3% | 61.8% (range 61.8%–61.9%) | 61.2% |
<!-- BENCHMARK_EVOLUTION_TABLE_END -->

[CSV data](assets/charts/data/release-evolution.csv)

## Gate outcomes and unmet targets

Thresholds come verbatim from
[`bench/eval/quality_gates.json`](../bench/eval/quality_gates.json). Current
primary outcomes are **17 PASS / 13 FAIL** (plus no UNEVALUATED primary gate
rows); every FAIL is shown below and no threshold was weakened. FAIL rows
include LongMemEval engineering targets (recall@5, complete session@5, P95
latency and ingestion), LoCoMo full/engineering quality targets (recall@5,
multi-hop recall@5, complete evidence@5 and complete session@5), LoCoMo
complete-evidence regression guard, and LongMemEval performance latency and
ingestion targets. LoCoMo P95 latency and ingestion targets pass in the primary
run.

<!-- BENCHMARK_GATES_TABLE_START -->
| Gate / target family | Metric | Target | Measured | Outcome | Threshold source |
| --- | --- | --- | --- | --- | --- |
| longmemeval-full-targets | recall_at_5 | >= 0.95 | 0.9533 | PASS | bench/eval/quality_gates.json |
| longmemeval-full-targets | recall_at_20 | >= 0.99 | 0.9935 | PASS | bench/eval/quality_gates.json |
| longmemeval-full-targets | complete_session_coverage_at_5 | >= 0.92 | 0.8936 | FAIL | bench/eval/quality_gates.json |
| longmemeval-full-targets | complete_session_coverage_at_20 | >= 0.9 | 0.9830 | PASS | bench/eval/quality_gates.json |
| longmemeval-full-targets | complete_evidence_coverage_at_5 | >= 0.9 | 0.9106 | PASS | bench/eval/quality_gates.json |
| longmemeval-full-targets | complete_evidence_coverage_at_20 | >= 0.9 | 0.9894 | PASS | bench/eval/quality_gates.json |
| longmemeval-full-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS | bench/eval/quality_gates.json |
| locomo-full-targets | recall_at_5 | >= 0.75 | 0.6178 | FAIL | bench/eval/quality_gates.json |
| locomo-full-targets | by_category.multi_hop.recall_at_5 | >= 0.5 | 0.3705 | FAIL | bench/eval/quality_gates.json |
| locomo-full-targets | ingestion.records_per_sec | >= 250 | 259.61 rec/s | PASS | bench/eval/quality_gates.json |
| beir-scifact-bm25 | recall_at_5 | >= 0.65 | 0.7226 | PASS | bench/eval/quality_gates.json |
| beir-scifact-bm25 | ndcg_at_k | >= 0.6 | 0.6645 | PASS | bench/eval/quality_gates.json |
| beir-scifact-hippocampai-full | recall_at_5 | >= 0.5 | 0.7343 | PASS | bench/eval/quality_gates.json |
| beir-scifact-hippocampai-full | ndcg_at_k | >= 0.5 | 0.6783 | PASS | bench/eval/quality_gates.json |
| longmemeval-engineering-targets | recall_at_5 | >= 0.97 | 0.9533 | FAIL | bench/eval/quality_gates.json |
| longmemeval-engineering-targets | complete_session_coverage_at_5 | >= 0.95 | 0.8936 | FAIL | bench/eval/quality_gates.json |
| longmemeval-engineering-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS | bench/eval/quality_gates.json |
| longmemeval-engineering-targets | latency_p95_ms | <= 100 | 153.0 ms | FAIL | bench/eval/quality_gates.json |
| longmemeval-engineering-targets | ingestion.records_per_sec | >= 200 | 79.64 rec/s | FAIL | bench/eval/quality_gates.json |
| locomo-engineering-targets | recall_at_5 | >= 0.85 | 0.6178 | FAIL | bench/eval/quality_gates.json |
| locomo-engineering-targets | by_category.multi_hop.recall_at_5 | >= 0.75 | 0.3705 | FAIL | bench/eval/quality_gates.json |
| locomo-engineering-targets | latency_p95_ms | <= 50 | 48.1 ms | PASS | bench/eval/quality_gates.json |
| locomo-engineering-targets | ingestion.records_per_sec | >= 250 | 259.61 rec/s | PASS | bench/eval/quality_gates.json |
| locomo-regression-complete-evidence | complete_evidence_coverage_at_5 | >= 0.8 | 0.5743 | FAIL | bench/eval/quality_gates.json |
| locomo-regression-complete-evidence | complete_session_coverage_at_5 | >= 0.85 | 0.7988 | FAIL | bench/eval/quality_gates.json |
| longmemeval performance target | mean_context_tokens | <= 4096 | 3204.9 tokens | PASS | bench/eval/quality_gates.json |
| longmemeval performance target | latency_p95_ms | <= 100 | 153.0 ms | FAIL | bench/eval/quality_gates.json |
| longmemeval performance target | records_per_sec | >= 100 | 79.64 rec/s | FAIL | bench/eval/quality_gates.json |
| locomo performance target | latency_p95_ms | <= 50 | 48.1 ms | PASS | bench/eval/quality_gates.json |
| locomo performance target | records_per_sec | >= 250 | 259.61 rec/s | PASS | bench/eval/quality_gates.json |
<!-- BENCHMARK_GATES_TABLE_END -->

[CSV data](assets/charts/data/gates.csv)

## Repeated-run variability

Two independent clean-state full runs at commit `08cf295` for LongMemEval-S and
LoCoMo. Delta = run 2 − run 1; range = |delta|; stdev is sample standard
deviation over the two runs. Per-run statistical uncertainty is the 95%
percentile bootstrap CI recorded in each artifact.

<!-- BENCHMARK_VARIABILITY_TABLE_START -->
| Benchmark | Metric | Run 1 | Run 2 | Delta | Std dev | Range |
| --- | --- | --- | --- | --- | --- | --- |
| locomo | complete_evidence_coverage_at_5 | 0.5743 | 0.5758 | +0.0015 | 0.0011 | 0.0015 |
| locomo | complete_session_coverage_at_5 | 0.7988 | 0.7962 | -0.0025 | 0.0018 | 0.0025 |
| locomo | ingestion_duration_sec | 22.6569 | 22.4332 | -0.2237 | 0.1582 | 0.2237 |
| locomo | latency_p50_ms | 33.87 ms | 33.63 ms | -0.24 ms | 0.17 | 0.24 |
| locomo | latency_p95_ms | 48.11 ms | 46.78 ms | -1.33 ms | 0.94 | 1.33 |
| locomo | latency_p99_ms | 80.01 ms | 79.78 ms | -0.22 ms | 0.16 | 0.22 |
| locomo | mean_context_tokens | 496.1682 | 495.6913 | -0.4768 | 0.3372 | 0.4768 |
| locomo | ndcg_at_k | 0.5632 | 0.5634 | +0.0002 | 0.0001 | 0.0002 |
| locomo | recall_at_10 | 0.6659 | 0.6652 | -0.0007 | 0.0005 | 0.0007 |
| locomo | recall_at_20 | 0.6920 | 0.6916 | -0.0003 | 0.0002 | 0.0003 |
| locomo | recall_at_5 | 0.6178 | 0.6188 | +0.0010 | 0.0007 | 0.0010 |
| locomo | records_per_sec | 259.61 rec/s | 262.20 rec/s | +2.59 rec/s | 1.83 | 2.59 |
| longmemeval | complete_evidence_coverage_at_5 | 0.9106 | 0.9106 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | complete_session_coverage_at_5 | 0.8936 | 0.8936 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | ingestion_duration_sec | 299.7022 | 287.4431 | -12.2591 | 8.6685 | 12.2591 |
| longmemeval | latency_p50_ms | 87.12 ms | 83.28 ms | -3.84 ms | 2.72 | 3.84 |
| longmemeval | latency_p95_ms | 153.04 ms | 127.15 ms | -25.90 ms | 18.31 | 25.90 |
| longmemeval | latency_p99_ms | 197.39 ms | 187.79 ms | -9.59 ms | 6.78 | 9.59 |
| longmemeval | mean_context_tokens | 3204.8780 | 3203.7360 | -1.1420 | 0.8075 | 1.1420 |
| longmemeval | ndcg_at_k | 0.9284 | 0.9284 | -0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_10 | 0.9764 | 0.9764 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_20 | 0.9935 | 0.9935 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_5 | 0.9533 | 0.9540 | +0.0007 | 0.0005 | 0.0007 |
| longmemeval | records_per_sec | 79.64 rec/s | 83.03 rec/s | +3.40 rec/s | 2.40 | 3.40 |
<!-- BENCHMARK_VARIABILITY_TABLE_END -->

[CSV data](assets/charts/data/variability.csv)

## Competitor comparison methodology and status

No competitor engine run was executable in this environment. The supported
competitors below appear **only** in this methodology/status table and its CSV;
they are never rendered as zero or missing chart bars or assigned scores.

<!-- BENCHMARK_COMPETITOR_TABLE_START -->
| Competitor | Status | Available | Reason | Methodology / comparability |
| --- | --- | --- | --- | --- |
| Mem0 | BLOCKED | no | No verified local competitor adapter run was executable in this environment; optional package/API configuration unavailable; no score is fabricated or inferred. | matched protocol + verified adapter required; no score claimed |
| Zep | BLOCKED | no | Hosted Zep service requires credentials not available locally; Zep Cloud is not approximated by Graphiti OSS; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
| Graphiti | BLOCKED | no | Requires an isolated Neo4j service, graphiti-core and configured providers; adapter unverified and services unavailable locally; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
| Letta | BLOCKED | no | Optional Letta/MemGPT adapter and runtime are unavailable in the local environment; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
| MemOS | BLOCKED | no | Optional MemOS package/adapter is unavailable in the local environment; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
| Cognee | BLOCKED | no | Requires configured LLM/embedding providers and graph/vector services; adapter unverified and dependencies unavailable locally; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
| Supermemory | BLOCKED | no | Requires the official SDK/API configuration and credentials; unavailable locally; no score is fabricated. | matched protocol + verified adapter required; no score claimed |
<!-- BENCHMARK_COMPETITOR_TABLE_END -->

[CSV data](assets/charts/data/competitor-status.csv)

## Blocked comparisons and missing evaluations

<!-- BENCHMARK_BLOCKED_TABLE_START -->
| Comparison / suite | Status | Reason |
| --- | --- | --- |
| Official QA answer/judge accuracy (LongMemEval / LoCoMo / MemoryAgentBench) | BLOCKED | No answer/judge LLM credentials or local runtime configured; all quality metrics are retrieval-only adapted-protocol measurements, not end-to-end answer accuracy. |
| LongMemEval-M | BLOCKED | Official dataset/spec is not available or pinned in bench/comparison-lock.json; no substitute dataset or score is claimed. |
| Competitor engine runs (Mem0, Zep, Graphiti, Letta, MemOS, Cognee, Supermemory) | BLOCKED | Verified local adapters, optional packages, credentials or graph services are unavailable; no competitor score is fabricated and unavailable engines appear only in the methodology/status table. |
| MemoryAgentBench QA accuracy and remaining competencies | PARTIAL/BLOCKED | Conflict Resolution (8 rows / 800 questions) is ingested and queried retrieval-only; official QA accuracy requires an answer/judge LLM and upstream exports contain no per-chunk gold evidence labels. Accurate Retrieval, Long-Range Understanding and Test-Time Learning exceed the local compute budget and remain blocked. |
| 1M and 10M real-infrastructure scale tiers | BLOCKED | Local single-node capacity cannot certify 1M/10M tiers; 1K/10K and a clearly labelled synthetic 100K read-scale tier are published separately in Category D; 1M/10M are never fabricated, extrapolated or reported as zero. |
| Sparse neural/SPLADE and late-interaction model evaluation | BLOCKED | No matching pinned local model/package was available in the benchmark environment; no scores are inferred. |
| Official BEIR / MTEB / VectorDBBench / ANN-Benchmarks / SWE leaderboard submissions | BLOCKED | Published BEIR results use an adapted memory-engine ingestion protocol, not the official leaderboard evaluator or submission process; external suites are not available locally and no official leaderboard score is claimed. |
<!-- BENCHMARK_BLOCKED_TABLE_END -->

[CSV data](assets/charts/data/blocked-comparisons.csv)

## Dataset methodology verification

- **LongMemEval-S:** pinned revision `98d7416c24c778c2fee6e6f3006e7a073259d48f`
  and report SHA-256 recorded; full 500 questions, 470 retrieval-evidence
  questions, 30 abstention questions excluded from retrieval gold evidence.
  Official QA/autojudge is blocked; published scores are retrieval-only adapted
  session-ingestion results.
- **LoCoMo:** pinned revision `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` and
  report SHA-256 recorded; 10 conversations / 1,986 QA (1,973 evidence-scored),
  CC BY-NC 4.0 dataset not redistributed; turn ingestion adapted retrieval-only.
- **BEIR SciFact and NFCorpus:** pinned archive SHA-256 plus per-file SHA-256
  for `corpus.jsonl`, `queries.jsonl`, `test.tsv`; SciFact 5,183 docs / 300
  queries, NFCorpus 3,633 docs / 323 queries. Native results use adapted
  memory-engine ingestion and are not official BEIR/MTEB leaderboard
  submissions; BM25 is an in-process sparse control.
- **MemoryAgentBench Conflict Resolution:** 8 rows / 800 questions, file
  SHA-256 recorded, upstream lacks per-chunk gold evidence labels; retrieval
  metrics are `unevaluated`, QA blocked.
- **LongMemEval-M:** not pinned or available; no substitute dataset or score is
  claimed. Official QA, competitor engine runs, sparse/late-interaction models
  and 1M/10M tiers remain blocked as listed above.
- Full details: [Benchmark methodology](benchmarks/METHODOLOGY.md).

## Reproducing and validating the publication

Use disposable local Qdrant storage, SQLite state and prefixed collections; never
point benchmark runs at production data. The sanitized exact commands and
non-secret environment are in
[`docs/benchmarks/full-dataset-eval/commands.json`](benchmarks/full-dataset-eval/commands.json).
All charts, CSV tables and marked tables are regenerated deterministically from
the manifest and measured artifacts:

```bash
python -m bench.generate_readme_charts --check
python -m bench.generate_readme_charts --update-docs
```

Older benchmark campaigns and historical implementation narratives are preserved
behind the [Engineering history index](ENGINEERING_HISTORY.md) and are not
current status claims.
