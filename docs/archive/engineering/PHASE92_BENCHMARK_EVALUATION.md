# Phase 92: Benchmark Evaluation and Reproducible Publication

Status: **MEASURED / PARTIAL** — retrieval-only adapted-protocol runs on a
clean commit `08cf29576955bcaeda42c1be8e1deeffcbe1c60a` (`dirty=False`). Official answer/judge QA accuracy,
LongMemEval-M, full MemoryAgentBench QA/remaining competencies, competitor
engine runs and 1M/10M external load tiers remain **BLOCKED/PARTIAL**; no
scores are fabricated and no thresholds were weakened.

## Protocol separation (retrieval vs answer quality)

All reported runs use `LLM_PROVIDER=none`, `--no-qa`, `ENABLE_TELEMETRY=false`,
`ENABLE_SPAN_VECTORS=false`, `CACHE_BACKEND=local`, `EMBED_DEVICE=mps`,
`RERANK_DEVICE=mps`, batch 128, fresh disposable local Qdrant `v1.20.4`
storage and fresh SQLite state per native run on Apple M2 Pro (16 GB).
These are **adapted retrieval-only** measurements, not official
leaderboard or end-to-end answer accuracy. Track A controlled sparse BM25
baselines and Track B native HippocampAI runs are reported separately and
never merged into one leaderboard. Bootstrap 95% confidence intervals and
raw per-question artifacts are included; two independent clean-state full
runs for LongMemEval-S and LoCoMo quantify run-to-run variability.

## Datasets, pins and evaluation class

| Dataset / split | Protocol / scale | Pin (see `bench/comparison-lock.json`) | Artifacts class |
| --- | --- | --- | --- |
| LongMemEval-S full (500 questions) | session-ingest batch 128, retrieval-only | file SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`; lock `98d7416c24c778c2fee6e6f3006e7a073259d48f` | `full_certification` (2 independent runs) |
| LoCoMo full (10 conversations / 1,986 QA) | turn-ingest batch 128, retrieval-only | file SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`; lock `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` | `full_certification` (2 independent runs) |
| BEIR SciFact full (5,183 docs / 300 test queries) | document-ingest, adapted memory-engine protocol | zip SHA-256 `sha256:536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` | `full_certification` |
| BEIR NFCorpus full (3,633 docs / 323 test queries; added Phase 92) | document-ingest, adapted memory-engine protocol | zip SHA-256 `sha256:efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b` | `full_certification` |
| MemoryAgentBench Conflict Resolution (8 rows / 800 questions; added Phase 92) | chunked context (1,200 chars) as turn-ingest, retrieval-only diagnostic | lock `huggingface:ai-hyz/MemoryAgentBench@7ea066982b140a19337e17e60d45d4076e042faf` | `diagnostic_ablation` (no per-chunk gold evidence labels; QA blocked) |
| LongMemEval-M | — | official dataset/spec not available/pinned | **BLOCKED** |

LongMemEval-S/LoCoMo dataset pins are unchanged from Phase 86 and remain
pinned by immutable revisions in `bench/comparison-lock.json`; BEIR SciFact,
BEIR NFCorpus and MemoryAgentBench pins were added with verified checksums
/ Hugging Face dataset revision.

## Headline metrics with 95% confidence intervals

| Dataset / engine | Recall@5 [95% CI] | Recall@20 | nDCG@10 [95% CI] | Complete evidence@5 | Complete session@5 | Context tokens | P50 / P95 / P99 ms | Ingestion rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval-S full | HippocampAI native | 0.9533 [0.9371, 0.9668] | 0.9935 | 0.9284 [0.9128, 0.9446] | 0.9106 | 0.8936 | 3204.9 | 87.1 / 153.0 / 197.4 | 79.6 |
| LongMemEval-S full | BM25 control | 0.9180 [0.8978, 0.9381] | 0.9809 | 0.8928 [0.8735, 0.9125] | 0.8511 | 0.8340 | 32464.3 | 8.5 / 9.2 / 10.5 | 5551.5 |
| LoCoMo full | HippocampAI native | 0.6178 [0.5976, 0.6371] | 0.6920 | 0.5632 [0.5451, 0.5811] | 0.5743 | 0.7988 | 496.2 | 33.9 / 48.1 / 80.0 | 259.6 |
| LoCoMo full | BM25 control | 0.4853 [0.4632, 0.5072] | 0.6358 | 0.4232 [0.4053, 0.4413] | 0.4541 | 0.7628 | 474.8 | 4.4 / 5.3 / 5.6 | 211387.9 |
| BEIR SciFact full (adapted) | HippocampAI native | 0.7343 [0.6841, 0.7796] | 0.8602 | 0.6783 [0.6341, 0.7219] | 0.7100 | — | 5302.8 | 54.3 / 72.0 / 129.7 | 37.7 |
| BEIR SciFact full (adapted) | BM25 control | 0.7226 [0.6697, 0.7712] | 0.8259 | 0.6645 [0.6179, 0.7070] | 0.7000 | — | 7908.9 | 166.2 / 177.7 / 295.0 | 38395.5 |
| BEIR NFCorpus full (adapted) | HippocampAI native | 0.1215 [0.0978, 0.1465] | 0.1812 | 0.3220 [0.2875, 0.3579] | 0.0372 | — | 4956.9 | 40.1 / 59.5 / 142.6 | 37.9 |
| BEIR NFCorpus full (adapted) | BM25 control | 0.1204 [0.0946, 0.1448] | 0.1775 | 0.3107 [0.2770, 0.3457] | 0.0402 | — | 6124.5 | 118.5 / 123.6 / 135.8 | 37531.1 |
| MemoryAgentBench Conflict Resolution (retrieval-only) | HippocampAI native | unevaluated | — | unevaluated | — | — | 2883.5 | 37.9 / 51.8 / 75.5 | 115.6 |
| MemoryAgentBench Conflict Resolution (retrieval-only) | BM25 control | unevaluated | — | unevaluated | — | — | 3004.3 | 5.1 / 29.6 / 31.0 | 38261.0 |

MemoryAgentBench Conflict Resolution retrieval-column values are
`unevaluated` because upstream exports do not provide per-chunk gold
evidence labels; latency/context/ingestion are measured. QA accuracy for
LongMemEval, LoCoMo and MemoryAgentBench is **BLOCKED** without an
answer/judge LLM; no QA score is claimed. Detailed CI, gate, variability
and blocked tables are generated from this manifest in
[`docs/benchmarks.md`](BENCHMARKS_PAGE_LEGACY.md) and
[`docs/benchmarks/phase92-benchmarks/README.md`](../../benchmarks/full-dataset-eval/README.md).

## Repeated-run variability (two clean-state full runs)

| Benchmark | Metric | Run 1 | Run 2 | Delta | Std dev | Range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| locomo | complete_evidence_coverage_at_5 | 0.5743 | 0.5758 | +0.0015 | 0.0011 | 0.0015 |
| locomo | complete_session_coverage_at_5 | 0.7988 | 0.7962 | -0.0025 | 0.0018 | 0.0025 |
| locomo | ingestion_duration_sec | 22.66 | 22.43 | -0.22 | 0.16 | 0.22 |
| locomo | latency_p50_ms | 33.87 | 33.63 | -0.24 | 0.17 | 0.24 |
| locomo | latency_p95_ms | 48.11 | 46.78 | -1.33 | 0.94 | 1.33 |
| locomo | latency_p99_ms | 80.01 | 79.78 | -0.22 | 0.16 | 0.22 |
| locomo | mean_context_tokens | 496.1682 | 495.6913 | -0.4768 | 0.3372 | 0.4768 |
| locomo | ndcg_at_k | 0.5632 | 0.5634 | +0.0002 | 0.0001 | 0.0002 |
| locomo | recall_at_10 | 0.6659 | 0.6652 | -0.0007 | 0.0005 | 0.0007 |
| locomo | recall_at_20 | 0.6920 | 0.6916 | -0.0003 | 0.0002 | 0.0003 |
| locomo | recall_at_5 | 0.6178 | 0.6188 | +0.0010 | 0.0007 | 0.0010 |
| locomo | records_per_sec | 259.61 | 262.20 | +2.59 | 1.83 | 2.59 |
| longmemeval | complete_evidence_coverage_at_5 | 0.9106 | 0.9106 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | complete_session_coverage_at_5 | 0.8936 | 0.8936 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | ingestion_duration_sec | 299.70 | 287.44 | -12.26 | 8.67 | 12.26 |
| longmemeval | latency_p50_ms | 87.12 | 83.28 | -3.84 | 2.72 | 3.84 |
| longmemeval | latency_p95_ms | 153.04 | 127.15 | -25.90 | 18.31 | 25.90 |
| longmemeval | latency_p99_ms | 197.39 | 187.79 | -9.59 | 6.78 | 9.59 |
| longmemeval | mean_context_tokens | 3204.8780 | 3203.7360 | -1.1420 | 0.8075 | 1.1420 |
| longmemeval | ndcg_at_k | 0.9284 | 0.9284 | -0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_10 | 0.9764 | 0.9764 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_20 | 0.9935 | 0.9935 | +0.0000 | 0.0000 | 0.0000 |
| longmemeval | recall_at_5 | 0.9533 | 0.9540 | +0.0007 | 0.0005 | 0.0007 |
| longmemeval | records_per_sec | 79.64 | 83.03 | +3.40 | 2.40 | 3.40 |

Full two-run metrics, per-run confidence intervals and raw artifacts are
recorded in `variability.json` and `repeats/`.

## Unchanged gate outcomes

Central quality/performance gates (`bench/eval/quality_gates.json`) evaluated
against the measured artifacts: **17 PASS**, **13 FAIL**,
**0 UNEVALUATED**. Every gate row including unmet targets is
published verbatim in the generated table in `docs/benchmarks.md`; no
threshold was weakened or omitted. Main unmet targets remain LoCoMo/LME
retrieval quality and tail-latency/engineering targets and LME ingestion
throughput where measured below target; BEIR SciFact adapted native and BM25
gates pass against their unchanged thresholds. BEIR NFCorpus is an additional
adapted dataset published without new relaxed thresholds (informational rows).

## Commands, raw artifacts and staleness checks

- Full per-run exact argv, environment, dependency versions, dataset
  revisions and hashes are recorded in
  [`commands.json`](../../benchmarks/full-dataset-eval/commands.json) and each artifact's `provenance`.
- Each run emits `*_metrics.json` (provenance, aggregate metrics, bootstrap
  95% confidence intervals, gates inputs), `*.raw.json.gz` (per-question
  results), `*.summary.csv`, `*.csv`, and `*.md`; `p99_latency.json`
  recomputes P50/P95/P99 from packaged raw latency values and verifies
  agreement with headers (no inferred values).
- `docs/benchmarks/phase92-benchmarks/blocked/` records machine-readable
  availability/blocked statuses for MTEB, VectorDBBench, ANN-Benchmarks,
  SWE-bench, k6/Locust, and competitor adapters (pinned packages appear in
  `.github/workflows/memory-comparison.yml`; absent local credentials,
  services or packages are reported as BLOCKED, never fabricated).
- Publication is manifest-driven (`bench/benchmark_manifest.json` →
  `bench/generate_readme_charts.py`). The generator produces charts, the
  compact README table, detailed/gate/variability/blocked tables, and
  `--check` fails CI when committed charts/tables are stale relative to
  the manifest. `bench/comparison-lock.json` pins all datasets.

## Honest gaps / BLOCKED (no fabricated scores)

- **Official QA answer/judge accuracy (LongMemEval/LoCoMo/MemoryAgentBench)** — `BLOCKED`: No answer/judge LLM credentials or local runtime configured; all reported metrics are retrieval-only adapted-protocol measurements, not answer accuracy.
- **LongMemEval-M** — `BLOCKED`: Official dataset/spec not available or pinned in bench/comparison-lock.json; no substitute dataset or score is claimed.
- **Competitor engine runs (Mem0, Zep, LangGraph, Graphiti, Letta, MemOS, Cognee, Supermemory)** — `BLOCKED`: Optional packages/credentials/Neo4j services unavailable locally; workflow pins remain recorded in .github/workflows/memory-comparison.yml and optional runner availability artifacts; no scores are fabricated.
- **MemoryAgentBench QA accuracy and remaining competencies** — `PARTIAL/BLOCKED`: Conflict Resolution (8 rows / 800 q) is ingested and queried retrieval-only; official QA accuracy requires an answer/judge LLM and upstream exports have no per-chunk gold evidence labels. Accurate Retrieval, Long-Range Understanding and Test-Time Learning exceed local compute budget for full runs and remain blocked.
- **1M-10M real infrastructure scale and external k6/Locust load tests** — `BLOCKED`: Local capacity cannot certify 1M/10M tiers and k6/Locust binaries are unavailable; Phase 91 local isolated HTTP API+Qdrant load substitute is recorded separately and is not production capacity.

### Artifact checksums

| Artifact | SHA-256 |
| --- | --- |
| `additional_beir/beir_nfcorpus_bm25.csv` | `abe3349eea033284c1c8a573c1ea6c71c77d06b2dcae29de18875155bd586154` |
| `additional_beir/beir_nfcorpus_bm25.md` | `2f2fa5b0a2cda785427cdcaa8723c46579353d0e87ceb97014dd27c3782860dc` |
| `additional_beir/beir_nfcorpus_bm25.raw.json.gz` | `1b47948fd5858ec92601d17cdf21960184a0a1d4c0c890e3acd18a0f3042599c` |
| `additional_beir/beir_nfcorpus_bm25.summary.csv` | `42b0a2b7256b320aaff00f53d30ab6a3f02cf6c6b4e00d596b6de6fc5b624dc3` |
| `additional_beir/beir_nfcorpus_bm25_metrics.json` | `af7cf53f0f96f26c99b3bab75ffe4dc66ee396087f37d55a857236760ca33786` |
| `additional_beir/beir_nfcorpus_hippocampai.csv` | `e44c5039d8231c11c95c010620faca80aeb1cd4380e21a66a7499033163290c9` |
| `additional_beir/beir_nfcorpus_hippocampai.md` | `cc6d7fb1a72bd274611f1eff8d10a1ecff29b3fc04849eafa881500239e3ad6b` |
| `additional_beir/beir_nfcorpus_hippocampai.raw.json.gz` | `b1b9e665cd74270e073c70bd623289a1d733699cf3991cc6dc37b4d9391043c3` |
| `additional_beir/beir_nfcorpus_hippocampai.summary.csv` | `a930c3d4505742bda04e15cf978493ef3a21a9ab3212e7dec5b80ac13600f84e` |
| `additional_beir/beir_nfcorpus_hippocampai_metrics.json` | `854de5f19eddccaafef849a3b25cbac2095ef5bd7450bedd7c25aedd99700ce1` |
| `baselines/beir_scifact_bm25.csv` | `9070438b12af62b27aae699d0549a708ca613ba7f385580a5dd8e22822d5b11b` |
| `baselines/beir_scifact_bm25.md` | `629ef8aa449b3224dba85d6f7976e9eb8f8160108babef17fe621aab5c0f6eb8` |
| `baselines/beir_scifact_bm25.raw.json.gz` | `52739295372f14278a3e092ef19acb6407832a46f9507107da64d9cac91b4d35` |
| `baselines/beir_scifact_bm25.summary.csv` | `d2b8f5a50814a0db5efb38c5e0623ba9972dd97f5be270fdf6188bbb3d99e73c` |
| `baselines/beir_scifact_bm25_metrics.json` | `7154d94c593836cf60afee328c2f9cb8e3bc962f4d552d3271e326851e9a32c0` |
| `baselines/locomo_bm25_turn.csv` | `8b40730aaf6eaf2e965c983ac6a238e480a246acd9b5e0561bed54f712782483` |
| `baselines/locomo_bm25_turn.md` | `b0ebf7705ce88d5d55a1783951d1209edc67e936d790e529d613ff54922ab048` |
| `baselines/locomo_bm25_turn.raw.json.gz` | `f11270b6b26e59b874223eec452a3bf406b3d89fec796a26dc2f6a7eadc01f3f` |
| `baselines/locomo_bm25_turn.summary.csv` | `57d59a786536a5ab6fcb3787c8a4d2297e3d347ca73782eceb3498a39ccc8948` |
| `baselines/locomo_bm25_turn_metrics.json` | `b09b010df4642d75a59607bd55a7c7ab4639861b76579bc7c0f09ffa1e12ad97` |
| `baselines/longmemeval_bm25_session.csv` | `ff7b7df957c8a7d83df841c82a33f6fdc5902305e444317825cb36ffd2f02a3d` |
| `baselines/longmemeval_bm25_session.md` | `4648f0ff9e1e71783cfcdf9a280784a078df8dae4de08f9cff29f72324f70d80` |
| `baselines/longmemeval_bm25_session.raw.json.gz` | `20c7763e7cacb88c9fda57bcd108e63313edde0497aad9e8e495b71172c6923b` |
| `baselines/longmemeval_bm25_session.summary.csv` | `195e895e2bffe1ee13b50b5cae85d31e20e2ca5dd3a37ca7e2ff5e7a9f9481fe` |
| `baselines/longmemeval_bm25_session_metrics.json` | `c36363f2a59fa6fd5c47e7406d23468e7efce33baa63ce6967c1aad1db485d44` |
| `beir_scifact_hippocampai.csv` | `a10e61f0c3c82b2b07e7fba7ec034656a2d83d9c0ef9cb7d85c4520e36016d6b` |
| `beir_scifact_hippocampai.md` | `06aae33ebd8acf505b8d144719d03baa586e159d30341170022f3703c642edee` |
| `beir_scifact_hippocampai.raw.json.gz` | `98e6d0f358dce7d5db6c9fc231f8186aca889de9d8591bcde4c6f761a4555e7f` |
| `beir_scifact_hippocampai.summary.csv` | `9f66df6e9b5ddf81aaace8db0a6c3e0a8809d87df1bee49c0f7d8515a9c01c1d` |
| `beir_scifact_hippocampai_metrics.json` | `1b4d3d424c0a4db32535197e09d34662225190d1948ad0040f53c845542dac6b` |
| `blocked/ann_benchmarks_status.json` | `c03ec38ac19dd87557d469f5bce6315660af041488a4bfb5d207f0d0d7ea8f5b` |
| `blocked/ann_benchmarks_status.md` | `996832086e8ab4d0f8a6d8ead1b67def1a5fdf5065c9a9856ea63c48d593285d` |
| `blocked/competitor_engines_status.json` | `efc3336f439dd4744a1644cad12eac134b62f2ec33b92235d3bc0784e450d077` |
| `blocked/loadtest_status.json` | `845de3bd7c7489d76aaecc2cf3143de35b10e0e79dd17878948d86344540cfe0` |
| `blocked/loadtest_status.md` | `cccd91d412e4f5afa3c817cdfcbf3c4c4f6979ef6e3b399467429d54f0299d66` |
| `blocked/mteb_status.json` | `1ec58de9d68eb001b35107ea1b0c7f676aff525683bb8a470abeb19f6aa16171` |
| `blocked/mteb_status.md` | `7d73bc98d374ae3b3c79a2f09b8930fb71c8c79e9157a020fd86acbd7c0c6df5` |
| `blocked/swe_bench_status.json` | `615a6bbfdf8d8d6be639751c7b99d57c30893a20ca1d50be62f79bf8651854bb` |
| `blocked/swe_bench_status.md` | `cb71fa7fc9e093689b637c8cbd3a35145b57884e2790ef000dfb8201fab86626` |
| `blocked/vectordb_bench_status.json` | `5f4fae12ed93c8a7cbe04545d255890fd8b53f8e8903c112be9afcac3de1efe6` |
| `blocked/vectordb_bench_status.md` | `ab6bed0c4630e587d3dafb1f70ee243cbdedc884889b4d1c443f5beb18aaea8b` |
| `commands.json` | `7ce16170ede93848da025039e1187169db513ab020d79b1fbc773d2acba33069` |
| `locomo_full_engine.csv` | `ae5d37b3d6ca9af71eeaacab9726ea4a0d90c2d003d65ae17843c794c1789df4` |
| `locomo_full_engine.md` | `dd2fc543cde3f9278796dfb3a1cfec61c4c062cdd68135e12ccbaf296e354309` |
| `locomo_full_engine.raw.json.gz` | `27fe087dab622fd84580af5a456321f629bbe9bf3117b868eb5b20315d97c1af` |
| `locomo_full_engine.summary.csv` | `8c63c5b1989df1d7a1dde596c4b687d05fce86c9bcb0a657c9477e3a108ea5e9` |
| `locomo_full_engine_metrics.json` | `a60ade062ed32fbdb0608c0e88e3d69320df56b7828feacb4811597a7aa0de17` |
| `longmemeval_full_engine.csv` | `8e0a2ff5443596fcbb7fdb836d81d4e51a952703e3ac2d8cff83079341abc57a` |
| `longmemeval_full_engine.md` | `27d24587246b64bf0ca334a43a808877c0f25ac2fc92ab1ef125d7f4016f45cb` |
| `longmemeval_full_engine.raw.json.gz` | `2c4e7e6193c5c6648c873b481482068ee4a90aef86f8781dd14f1e4c888d5078` |
| `longmemeval_full_engine.summary.csv` | `0341d80ab0b877361e737ef56e470d2d580493648d87f10040d64213b674611d` |
| `longmemeval_full_engine_metrics.json` | `8c57f94312285777eed745c2a5c1e8e27778c24de9ef2cc184f4bc6f17831ead` |
| `memoryagentbench/mab_conflict_resolution_bm25.csv` | `47d44b2ad14d4942f2854fc8ac21edd7fe225a9b17a87c2cfc070bb3ed0d6ff7` |
| `memoryagentbench/mab_conflict_resolution_bm25.md` | `abad45544d3b87882009466228fcb34f3c02ee65d977dc01b263581ab8c6cbfc` |
| `memoryagentbench/mab_conflict_resolution_bm25.raw.json.gz` | `b7309eb9e36366a43913039aed6e429c1f9f88c3e35f074a36d04182211a214e` |
| `memoryagentbench/mab_conflict_resolution_bm25.summary.csv` | `fcf6fa057e28911dfe430473dc324cca8647e9b5ef832e23a80b9269c3b06645` |
| `memoryagentbench/mab_conflict_resolution_bm25_metrics.json` | `47707771d249dba502d66d00a6712986867c098c0c35faed932330f97c70b22a` |
| `memoryagentbench/mab_conflict_resolution_hippocampai.csv` | `ca50fa1bb3ca6144dded6dea470e6d685223650c79da5eb83eecb775450ea4df` |
| `memoryagentbench/mab_conflict_resolution_hippocampai.md` | `fc1300386aeb489845a9edb4af8d243a35bee19e1ef214550133cd638beb4323` |
| `memoryagentbench/mab_conflict_resolution_hippocampai.raw.json.gz` | `728a87ffcd39824b550d04140ae1c38b6091837e86edd62f2f11248264505102` |
| `memoryagentbench/mab_conflict_resolution_hippocampai.summary.csv` | `53d13ae1a1e9ed1145eb8bcf8f754af364f9abe3bbca4f37a9138785721e21f1` |
| `memoryagentbench/mab_conflict_resolution_hippocampai_metrics.json` | `f1bc4f8a8d144bfdd755a1010300f50f9df5975d38a5909b8fb06c2d986244e1` |
| `p99_latency.json` | `32485b2965d409878fc7d3f76c38c1a84027411225edcb3dca260654546977b6` |
| `repeats/locomo_full_engine_r2.csv` | `30af32699f84d22153f3d49c64703633a661215a649d0f2c394d22a46e352c38` |
| `repeats/locomo_full_engine_r2.md` | `1075e09aa167ea0a32b39cb14ab6b0cc28906ff12c547f75fe93d8cc37639662` |
| `repeats/locomo_full_engine_r2.raw.json.gz` | `8f9e74e66d2a3be704b14304a5e8bf560a756d395849cfb1be7d640ef79cacc4` |
| `repeats/locomo_full_engine_r2.summary.csv` | `e5bf288a6164d06300880a2e7094177887ecaae867cb1b4989b0b79e5aad5cd5` |
| `repeats/locomo_full_engine_r2_metrics.json` | `70c7d256f98cbfd09edf193c473fd1fd4ca6cc9002b3533bd232079c09286930` |
| `repeats/longmemeval_full_engine_r2.csv` | `1a498b764cf53ff6254bfc51231205c86364995d076ba31a5d31aa122d2e1da6` |
| `repeats/longmemeval_full_engine_r2.md` | `a1a4440f4771227d79f532aa7eb5c2c1c05ca3a2eec67b36bf4ca36be6081285` |
| `repeats/longmemeval_full_engine_r2.raw.json.gz` | `00b4012e4fe65205007b09b9928d736d340323896d4912aff65cbe4c4aae5e37` |
| `repeats/longmemeval_full_engine_r2.summary.csv` | `bbe2d02e64fa5c2a9495b9a4ae368f3b27499dfbbd56496272000f1e1258c5f8` |
| `repeats/longmemeval_full_engine_r2_metrics.json` | `ed9fe3e9c5109a292c92cc3ee8b8fd1e7dfbc849f3667ec688641003741ff0c5` |
| `variability.json` | `1bf3b2f2686af76f1ef2ce54b303c48ca9753a13a0da105ca388b4c112babb3e` |
