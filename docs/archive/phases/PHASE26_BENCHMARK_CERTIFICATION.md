# Phase 26 — industry benchmark certification and retrieval hardening

Certification date: 2026-12-27 UTC  
Hardware: Apple M2 Pro, 10 CPUs, 16 GB RAM, macOS 15.8.4 arm64  
Execution: CPU-only, local disposable Qdrant, `LLM_PROVIDER=none`,
`TORCH_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, embedding
`BAAI/bge-small-en-v1.5` (pinned lock `5c38ec7c…`), balanced retrieval profile
with native reranking defaults, no cloud calls.

**Publication policy:** only actual benchmark datasets are published here.
Synthetic fixtures, generated documents and synthetic microbenchmarks are
internal test/profiling utilities and are not published benchmark results.

Generated dashboard: [`dashboard.md`](../../benchmarks/phase26-certification/dashboard.md)
· `dashboard.json` · `dashboard.csv` · `dashboard_categories.csv`  
All source reports (JSON, Markdown, CSV, bootstrap summary CSV): artifacts under
[`docs/benchmarks/phase26-certification/artifacts/`](../../benchmarks/phase26-certification/artifacts).

## Dataset provenance, licenses and labels

| Dataset | Version / SHA-256 | License | Published label |
| --- | --- | --- | --- |
| LongMemEval-S cleaned (full 500 questions) | `xiaowu0162/LongMemEval` / lock `98d7416c…`; file SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` | MIT | `adapted` (engine ingestion adapts sessions/turns to memory records; retrieval-only) |
| LoCoMo (`locomo10.json`, all 10 conversations, 1,986 QA) | `snap-research/locomo` / lock `3eb6f2c5…`; file SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` | CC BY-NC 4.0 (non-commercial research; upstream LICENSE.txt) | `adapted` (retrieval-only) |
| BEIR SciFact (5,183 corpus docs, 300 test queries with qrels) | UKP BEIR archive SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` | Dataset-specific BEIR/upstream license (verify dataset card) | `adapted` (memory-adapter ingestion/ranking) |
| MemoryAgentBench conflict-resolution Parquet (actual upstream file) | `ai-hyz/MemoryAgentBench`; SHA-256 `24d5c3f0…` | MIT | `preliminary` integration validation only; not a leaderboard score |

No answer-generation model or judge credential was available locally; therefore
all published full-dataset measurements are **retrieval-only**, and the
official end-to-end QA/abstention track (Track C) remains **not measured**.
LongMemEval official judge templates/abstention prompts, LoCoMo deterministic
category scoring and MemoryAgentBench ingestion are implemented and covered by
offline tests, but unexecuted QA protocols are not claimed.

## Defects found and fixed in this phase

1. **CodeQL alert #13 / audit logging:** `src/hippocampai/audit/logger.py` wrote a
   redacted free-form description to the standard logger. It now logs only
   action/event/user/resource identifiers; descriptions remain in the audit
   event store only. Added regression test
   `tests/test_phase12_security_limits_redaction.py::TestLogRedaction::test_audit_logger_never_writes_freeform_description_to_standard_logs`.
   Local security/redaction suite: 15 passed.
2. **Recall@20 cutoff bug (commit `464facd`):** the harness retrieved only the
   configured top-`k` (default 10), making Recall@20 equal to Recall@10 even when
   20 was requested. The harness now retrieves up to `max(cutoffs)` for cutoff
   scoring while keeping answer context/context-token accounting at configured
   `k` (commit `52e5c2b`).
3. **Retrieval routing loss (commit `aeeea1c`):** automatic content categorization
   overrides explicit `type="fact"` and placed roughly half of real conversation
   sessions in the preferences collection. Balanced/deep retrieval routed a
   factual query to only one collection and skipped the other whenever the
   primary returned ≥`k` candidates, systematically missing evidence. Balanced
   and deep profiles now search both typed collections up front while fast
   profile preserves single-collection routed latency. Tests cover both paths.
4. **Automatic retrieval profile:** added `automatic` profile selection (commit
   `f8f1c3e`) that routes multi-session/temporal/update queries to deep,
   identifier lookups to fast, and the rest to balanced adaptive hybrid.

## LongMemEval-S full 500-question retrieval results

Full cleaned LongMemEval-S (500 questions: 470 answerable with gold evidence +
30 abstention questions). Retrieval scoring excludes abstention questions from
gold-evidence metrics (abstention is a QA metric and is not claimed locally).
Session-mode ingests one memory record per LongMemEval session (23,867 records;
246,738 source turns); turn-mode ingests one record per turn (246,738 records).
Session-mode and turn-mode are separate protocol boards and are **not** merged.

| Artifact / track | Mode | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Complete session@5 / @20 | Context tokens | P50/P95 ms | Failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |
| HippocampAI, Track B native ([report](../../benchmarks/phase26-certification/artifacts/longmemeval_full_engine/report.md)) | session | 0.5482 | **0.9273** | 0.9659 | **0.9908** | 0.9020 | 0.8958 | 0.8830 / 0.9830 | 0.8681 / 0.9766 | 31,142 | 202.0 / 264.9 | 0 |
| BM25 sparse controlled, Track A ([report](../../benchmarks/phase26-certification/artifacts/longmemeval_full_bm25_session/report.md)) | session | 0.5602 | **0.9180** | 0.9533 | **0.9809** | 0.8975 | 0.8928 | 0.8511 / 0.9617 | 0.8340 / 0.9553 | 32,464 | 8.4 / 9.0 | 0 |
| BM25 sparse controlled, Track A ([report](../../benchmarks/phase26-certification/artifacts/longmemeval_full_bm25_turn/report.md)) | turn | 0.3720 | 0.6662 | 0.7705 | 0.8358 | 0.6575 | 0.6415 | 0.5511 / 0.7660 | 0.7277 / 0.9064 | 2,678 | 12.7 / 14.2 | 0 |

Per-category metrics, bootstrap CIs, question-level raw measurements and
failure lists are in the artifact JSON/CSV and dashboard category CSV. All 470
scored questions and 500 total questions were processed with zero failed
samples/queries. Actual ingestion: HippocampAI session-mode batch-128
`32.85 records/s` for long session records (726.6 s); BM25 sparse baseline runs
are in-memory and not comparable as engine throughput.

### LongMemEval target status

| Target | Measured | Status |
| --- | --- | --- |
| Full LongMemEval Recall@5 ≥ 90% | 0.9273 (engine, session mode); 0.9180 (controlled BM25) | **PASS (adapted retrieval-only)** |
| Full LongMemEval Recall@20 ≥ 97% | 0.9908 (engine); 0.9809 (controlled BM25) | **PASS (adapted retrieval-only)** |
| Complete multi-session coverage ≥ 90% | @5: 0.8681 engine / 0.8340 BM25 (**below**); @20: 0.9766 / 0.9553 | **FAIL at @5; PASS at @20** |
| Complete evidence coverage ≥ 90% | @5: 0.8830 / 0.8511 (**below**); @20: 0.9830 / 0.9617 | @5 FAIL; @20 PASS |
| Official answer-generation / abstention QA accuracy | not executed (no answer/judge LLM credentials) | **NOT MEASURED / externally blocked** |

## LoCoMo full retrieval results

All 10 conversations and 1,986 QA items (1,973 with annotated evidence; 13
items without evidence excluded from retrieval scoring). Turn-mode ingestion:
5,882 records for HippocampAI and BM25.

| Artifact / track | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Complete session@5 / @20 | Context tokens | P50/P95 ms | Ingest rec/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: |
| HippocampAI Track B ([report](../../benchmarks/phase26-certification/artifacts/locomo_full_engine/report.md)) | 0.3425 | 0.4286 | 0.4472 | 0.6035 | 0.4261 | 0.4107 | 0.3898 / 0.5530 | 0.8120 / 0.9199 | 440 | 56.0 / 70.9 | 200.2 (batch 128) |
| BM25 available-text baseline Track A ([report](../../benchmarks/phase26-certification/artifacts/locomo_full_bm25/report.md)) | 0.2731 | 0.4853 | 0.5640 | 0.6358 | 0.3954 | 0.4232 | 0.4541 / 0.5930 | 0.7628 / 0.8834 | 475 | 4.4 / 5.2 | in-memory |

Category labels use official LoCoMo encoding: multi-hop `0.206` Recall@5
(278 scored), temporal `0.437` (320), open-domain `0.165` (89), single-hop
`0.383` (840), adversarial `0.339` (446) for HippocampAI; full per-category
values and CIs are in the report artifacts. Retrieval-only: official
answer-generation F1/accuracy is **not measured** without an answer LLM.
LoCoMo license is non-commercial; the file is not committed to the repository.

## BEIR SciFact retrieval results (actual 300-query test split)

All corpus documents ingested once; Track A baselines use identical raw
records/model/hardware; Track B uses the native HippocampAI lifecycle.

| Artifact / track | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Complete evidence@5 / @20 | Context tokens | P50/P95 ms | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| BM25 sparse Track A ([report](../../benchmarks/phase26-certification/artifacts/beir_scifact_bm25/report.md)) | 0.5248 | 0.7226 | 0.7849 | 0.8259 | 0.6325 | 0.6645 | 0.7000 / 0.8067 | 7,909 | 171.3 / 180.0 | 0 |
| Qdrant dense-only Track A ([report](../../benchmarks/phase26-certification/artifacts/beir_scifact_dense_qdrant/report.md)) | 0.5787 | 0.7653 | 0.8452 | 0.8753 | 0.6845 | 0.7200 | 0.7400 / 0.8700 | 8,136 | 34.0 / 38.5 | 0 |
| Dense+BM25 hybrid Track A ([report](../../benchmarks/phase26-certification/artifacts/beir_scifact_hybrid/report.md)) | 0.5765 | 0.7961 | 0.8428 | 0.8786 | 0.6858 | 0.7199 | 0.7733 / 0.8633 | 8,048 | 241.7 / 255.6 | 0 |
| HippocampAI Track B native ([report](../../benchmarks/phase26-certification/artifacts/beir_scifact_hippocampai/report.md)) | 0.4746 | 0.7386 | 0.7844 | 0.8386 | 0.6053 | 0.6458 | 0.7133 / 0.8200 | 8,067 | 80.3 / 192.6 | 0 |

Ingestion throughput: dense/hybrid `~97–98 docs/s` single-record embedding,
HippocampAI `19.1 docs/s` single-record ingestion. These are adapted BEIR
protocol measurements, not official BEIR leaderboard submissions.

## MemoryAgentBench actual-data integration validation (not a scored result)

Actual `MemoryAgentBench` conflict-resolution Parquet rows (2 rows / 10
questions, 137 context chunks) were ingested and queried through the real
HippocampAI engine with zero failures (`71.7 chunks/s`, P50/P95 24.0/144.2 ms
latency) in
[`memoryagentbench_conflict_smoke`](../../benchmarks/phase26-certification/artifacts/memoryagentbench_conflict_smoke/report.md).
The dataset has no per-chunk evidence annotations (retrieval metrics null), and
the competency QA metric requires an LLM judge that is unavailable locally.
Full Accurate Retrieval / Test-Time Learning / Long-Range Understanding /
Conflict Resolution competency scores are therefore **NOT MEASURED**; this
artifact is integration evidence only and is excluded from the dashboard.

## Performance, latency, and token targets

| Objective | Evidence in this phase | Status |
| --- | --- | --- |
| LongMemEval Recall@5 ≥ 90% | 0.9273 full 500, adapted retrieval-only | **PASS** |
| LongMemEval Recall@20 ≥ 97% | 0.9908 full 500 | **PASS** |
| Complete multi-session coverage ≥ 90% | @5 0.8681; @20 0.9766 | **FAIL @5 / PASS @20** (cutoff must be stated) |
| Fast P95 ≤ 30 ms; Balanced ≤ 100 ms; Deep ≤ 300 ms; Research ≤ 200 ms stretch | Fast/deep/research full-dataset matrix not run. Strict first-query-per-synthetic-user Balanced P95: LongMemEval 264.9 ms (FAIL), LoCoMo 70.9 ms (PASS), BEIR 192.6 ms (FAIL). A copied-state single-user steady-state probe measured 808 ms first query (state warm/sync), 93 ms second, then 24–25 ms for three repeats. | **PARTIAL / NOT MEASURED for all profiles** |
| Batch ingestion ≥ 100 records/s (and ≥5× baseline) | LoCoMo engine 200.2 records/s (batch 128, actual records); LongMemEval session-mode engine 32.8 records/s (long 4–17k-char records); 5× baseline speedup not measured on actual datasets | **PARTIAL** (LoCoMo throughput PASS; LongMemEval session throughput FAIL; speedup NOT MEASURED) |
| ≥ 70% fewer cross-encoder updates; ≥ 50% fewer DB calls/write | Instrumented actual-dataset ablation not run in this phase; prior internal profiling is historical engine evidence, not published industry benchmark | **NOT MEASURED** |
| ≥ 50% context-token reduction | Paired context-assembly baseline not measured; same-mode engine vs BM25 context tokens: LongMemEval session 31,142 vs 32,464 (-4.1%), LoCoMo turn 440 vs 475 (-7.3%) | **NOT DEMONSTRATED** |
| Zero cross-tenant leakage / deleted-memory resurrection / protected evidence loss | Existing security/forgetting/suite gates remain; targeted local audit/security tests passed; no new benchmark-specific leakage run | Covered by existing regression suites/CI; not re-certified at 100K+ scale |
| 1K/10K/100K/1M/10M scale and concurrency 1/8/32/64/128/256 | Not rerun on actual benchmark datasets in this phase; harness supports synthetic scale/concurrency engineering runs, excluded from publication; 100K+ requires dedicated long-running host | **NOT MEASURED on industry datasets** |

Latency interpretation: the full LongMemEval harness runs one query per fresh
synthetic user/sample, so P50/P95 include first-touch per-user retrieval
state/caches. Repeated queries for the same user measured 24–25 ms after warm-up.
This is a strict cold-per-user protocol; it is not directly comparable to a
warm steady-state latency benchmark.

## Optional P1/P2 suites and honest blockers

Availability status artifacts are committed under
[`optional_suite_status/`](../../benchmarks/phase26-certification/optional_suite_status).

- MTEB, VectorDBBench, ANN-Benchmarks, SWE-bench Verified: **BLOCKED** locally
  (packages/datasets/Docker harness unavailable); runners write explicit
  BLOCKED JSON/Markdown and never fabricate metrics.
- k6 and Locust scripts are implemented in `bench/loadtest/`; load tools were
  not installed locally, so status is **BLOCKED** pending external tools and an
  isolated seeded API service.
- RULER: loader/adaptation is implemented (`--dataset ruler`); no actual RULER
  dataset/answer LLM run was executed locally. No RULER score is claimed.
- Competitor native engines (Mem0, LangGraph, Zep/Graphiti, Letta, Cognee,
  MemOS, Supermemory): optional packages/credentials unavailable locally;
  availability metadata is in `bench.eval.engines.engine_availability()`.
  No competitor timing or quality claim is published here.

## Reproducible commands

Pinned dataset downloads (revisions from `bench/comparison-lock.json`):

```bash
LME=$(python -c 'import json;print(json.load(open("bench/comparison-lock.json"))["longmemeval"])')
curl -fL "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/$LME/longmemeval_s_cleaned.json" -o /tmp/longmemeval.json

LO=$(python -c 'import json;print(json.load(open("bench/comparison-lock.json"))["locomo"])')
curl -fL "https://raw.githubusercontent.com/snap-research/locomo/$LO/data/locomo10.json" -o /tmp/locomo10.json

curl -fL "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip" -o /tmp/scifact.zip
echo "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165  /tmp/scifact.zip" | shasum -a 256 -c -
unzip -q /tmp/scifact.zip -d /tmp/scifact
```

Use a disposable Qdrant service and temporary state paths:

```bash
export QDRANT_URL=http://127.0.0.1:6333 CACHE_BACKEND=local LLM_PROVIDER=none ALLOW_CLOUD=false
export TORCH_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export SQLITE_PATH=/tmp/bench/auth.db JOBS_SQLITE_PATH=/tmp/bench/jobs.db LEXICAL_DB_PATH=/tmp/bench/lexical.db
export COLLECTION_FACTS=bench_facts COLLECTION_PREFS=bench_prefs COLLECTION_SESSIONS=bench_sessions

python -m bench.eval.run_eval --dataset longmemeval --path /tmp/longmemeval.json \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --ingest-batch-size 128 --result-label adapted \
  --fairness-track B_native_memory_engine --output /tmp/bench/out/longmemeval_full

python -m bench.eval.run_eval --dataset longmemeval --path /tmp/longmemeval.json \
  --engine bm25_sparse --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode session --result-label adapted \
  --fairness-track A_controlled_retrieval --output /tmp/bench/out/longmemeval_bm25_session

python -m bench.eval.run_eval --dataset locomo --path /tmp/locomo10.json \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-mode turn --ingest-batch-size 128 --result-label adapted \
  --fairness-track B_native_memory_engine --output /tmp/bench/out/locomo_full

python -m bench.eval.run_beir --path /tmp/scifact --engine dense_qdrant \
  --split test --cutoffs 1,5,10,20 --stats-samples 1000 --result-label adapted \
  --fairness-track A_controlled_retrieval --output /tmp/bench/out/beir_scifact

python -m bench.eval.dashboard --input /tmp/bench/out --output /tmp/bench/dashboard
python -m bench.eval.check_gates --input /tmp/bench/out/beir_scifact.json \
  --config bench/eval/quality_gates.json --gate beir-scifact-bm25 --output /tmp/bench/gate
```

## Artifact index and provenance notes

- Reports include commit, branch, dirty flag, timestamp, dataset signature and
  license, hardware, model/config/environment, raw per-question measurements,
  failures and bootstrap CIs.
- Engine LongMemEval/LoCoMo/MemoryAgentBench artifacts were captured at
  `aeeea1c`; BM25 and BEIR artifacts at `52e5c2b`. Engine artifact JSON
  provenance records a `postprocess.context_tokens` note: top-`k` context token
  means were recomputed from Qdrant payload texts after the harness context
  budget fix (`52e5c2b`); retrieval/ranking metrics were unchanged. Reproduction
  with the current code produces the same values directly.
- Historical Phase A–F artifacts in `docs/PHASE_A_F_EVIDENCE.md` are internal
  engineering profiling/regression evidence from a prior merged PR, not
  published industry benchmark results. Old comparison-results publication
  branches/workflows used a synthetic workload and a six-question subset and are
  retired from publication.
- No schema migration is required by this phase. Rollout/rollback is safe:
  benchmark runs use disposable Qdrant collections and temporary SQLite/state
  paths; published artifacts are immutable report files. Revert the relevant
  commits to roll back behavior; deleting disposable benchmark collections/
  temporary state does not affect production data. Existing migration `0005`
  guidance in [`docs/MIGRATIONS.md`](../../MIGRATIONS.md) is unchanged.

## Unmet criteria and external blockers

- Official LongMemEval answer-generation/abstention QA (Track C), LoCoMo
  end-to-end F1/accuracy, and MemoryAgentBench competency QA require an answer
  and/or judge LLM; not measured locally.
- Full MTEB, VectorDBBench, ANN-Benchmarks, SWE-bench Verified, k6/Locust and
  RULER runs are blocked by missing external tools/datasets/credentials; status
  artifacts and runnable wrappers are provided.
- Complete evidence/session coverage at cutoff 5 misses 90%; cutoff 20 clears
  its coverage target. Complete source-level coverage at cutoff 5 is reported
  as unmet rather than redefined.
- Strict cold-per-user LongMemEval balanced P95 (264.9 ms) and BEIR HippocampAI
  P95 (192.6 ms) exceed the 100 ms balanced objective; LoCoMo P95 (70.9 ms)
  meets it, and single-user steady-state repeated queries measured 24–25 ms.
- 100K/1M/10M scale, 128/256 concurrency, cross-encoder-update/DB-call
  reductions and ≥50% context-token reduction are not demonstrated on actual
  benchmarks; synthetic engineering sweeps are intentionally not published.
