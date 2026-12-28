# Phase 86: Final Recertification and Publication

Status: recertified on clean commit `f2def73a72b8f4eeae70ee7d482073d918169ac4` (`dirty=False`) with actual-dataset
retrieval-only adapted protocol (`LLM_PROVIDER=none`, `ENABLE_SPAN_VECTORS=false`,
`EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`, candidate pruning default 40). Official QA
answer/judge accuracy and competitor end-to-end comparisons remain **BLOCKED**; no QA
or competitor score is fabricated. Performance and accuracy targets below are reported
against unchanged gates. This publication PR contains only generated artifacts, docs,
charts and manifest/test updates; source code is identical to the measured clean commit.

## Final clean-commit measurements

Artifacts: `docs/benchmarks/phase86-certification/` (full LongMemEval-S 500, LoCoMo
1,986, BEIR SciFact 5,183 docs / 300 queries). One manifest
(`bench/benchmark_manifest.json`) feeds chart generation; README and benchmark tables
below are updated from these artifacts. P50/P95/P99 values are measured from the
artifacts and recorded in `p99_latency.json` (no inferred values).

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | BEIR SciFact full native |
| --- | ---: | ---: | ---: |
| Recall@5 | 0.9512 | 0.6124 (multi-hop 0.3724) | 0.7329 |
| Recall@10 | 0.9743 | 0.6586 | 0.8044 |
| Recall@20 | 0.9914 | 0.6876 | 0.8602 |
| nDCG@10 | 0.9262 | 0.5585 | 0.6776 |
| Complete evidence@5 | 0.9085 | 0.5682 | 0.7100 |
| Complete session@5 | 0.8915 | 0.7998 | — |
| Complete returned-evidence@5 | 0.9064 | 0.5682 | — |
| Mean context tokens | 3205.4 | 495.4 | 5302.6 |
| P50 / P95 / P99 ms | 96.4/153.7/222.8 | 50.5/67.5/118.1 | 108.4/126.6/243.3 |
| Ingestion rec/s | 75.3 | 256.9 | 21.9 |
| Failed queries / samples | 0/0 | 0/0 | 0/0 |
| Evaluation class | full_certification | full_certification | full_certification |

## Gate outcomes (unchanged targets)

| Gate / target family | Metric | Target | Measured | Outcome |
| --- | --- | ---: | ---: | --- |
| longmemeval-full-targets | recall_at_5 | >= 0.95 | 0.9512 | PASS |
| longmemeval-full-targets | recall_at_20 | >= 0.99 | 0.9914 | PASS |
| longmemeval-full-targets | complete_session_coverage_at_5 | >= 0.92 | 0.8915 | FAIL |
| longmemeval-full-targets | complete_session_coverage_at_20 | >= 0.9 | 0.9809 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_5 | >= 0.9 | 0.9085 | PASS |
| longmemeval-full-targets | complete_evidence_coverage_at_20 | >= 0.9 | 0.9872 | PASS |
| longmemeval-full-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9064 | PASS |
| longmemeval-engineering-targets | recall_at_5 | >= 0.97 | 0.9512 | FAIL |
| longmemeval-engineering-targets | complete_session_coverage_at_5 | >= 0.95 | 0.8915 | FAIL |
| longmemeval-engineering-targets | complete_returned_evidence_coverage_at_5 | >= 0.9 | 0.9064 | PASS |
| longmemeval-engineering-targets | latency_p95_ms | <= 100 | 153.7 ms | FAIL |
| longmemeval-engineering-targets | ingestion.records_per_sec | >= 200 | 75.31 rec/s | FAIL |
| locomo-full-targets | recall_at_5 | >= 0.75 | 0.6124 | FAIL |
| locomo-full-targets | by_category.multi_hop.recall_at_5 | >= 0.5 | 0.3724 | FAIL |
| locomo-full-targets | ingestion.records_per_sec | >= 250 | 256.89 rec/s | PASS |
| locomo-engineering-targets | recall_at_5 | >= 0.85 | 0.6124 | FAIL |
| locomo-engineering-targets | by_category.multi_hop.recall_at_5 | >= 0.75 | 0.3724 | FAIL |
| locomo-engineering-targets | latency_p95_ms | <= 50 | 67.5 ms | FAIL |
| locomo-engineering-targets | ingestion.records_per_sec | >= 250 | 256.89 rec/s | PASS |
| locomo-regression-complete-evidence | complete_evidence_coverage_at_5 | >= 0.8 | 0.5682 | FAIL |
| locomo-regression-complete-evidence | complete_session_coverage_at_5 | >= 0.85 | 0.7998 | FAIL |
| beir-scifact-hippocampai-full | recall_at_5 | >= 0.5 | 0.7329 | PASS |
| beir-scifact-hippocampai-full | ndcg_at_k | >= 0.5 | 0.6776 | PASS |
| beir-scifact-bm25 | recall_at_5 | >= 0.65 | 0.7226 | PASS |
| beir-scifact-bm25 | ndcg_at_k | >= 0.6 | 0.6645 | PASS |
| longmemeval performance target | mean_context_tokens | <= 4096 | 3205.4 tokens | PASS |
| longmemeval performance target | latency_p95_ms | <= 100 | 153.7 ms | FAIL |
| longmemeval performance target | records_per_sec | >= 100 | 75.31 rec/s | FAIL |
| locomo performance target | latency_p95_ms | <= 50 | 67.5 ms | FAIL |
| locomo performance target | records_per_sec | >= 250 | 256.89 rec/s | PASS |

## Coverage / reliability / load evidence

- Trusted-main CI/Sonar on the certified final source commit (`f2def73`): unit coverage
  31,765 / 48,528 = **65.46%**; merged unit+integration coverage 32,768 / 48,528 =
  **67.52%**; Sonar new-code lines 18,666 / 23,016 = **81.10%** (>=80% PASS) and
  SonarQube Scan run `52387106406` on `main` passed with 0 open new-code issues.
  Overall coverage >=85% remains **UNMET** and is not claimed.
- Actual local HTTP API + Qdrant load test (Phase 85 artifact): 200 requests at
  concurrency 8, 0 errors, 66.8 req/s, P50 108.0 / P95 150.5 / P99 181.7 ms;
  isolated local substitute, not a production SLA.
- Security/CI/branch protection: required checks and security workflows passed on
  every merged PR without `--admin` bypass; branch protection on `main` requires
  CI/security contexts with linear history and admin enforcement.

## Honest remaining gaps / BLOCKED

- LongMemEval engineering gate (R@5 >= .97, complete session >= .95, P95 <= 100 ms,
  ingestion >= 200 rec/s) and full gate outcomes are explicit in the table above;
  unmet targets remain **FAIL** (no criterion weakened).
- LoCoMo full/engineering gates (R@5 >= .75/.85, multi-hop >= .50/.75, P95 <= 50 ms)
  and regression guard outcomes are explicit in the table above; unmet targets remain
  **FAIL**.
- Overall coverage >=85% remains **UNMET**.
- 1M/10M real infrastructure tiers, k6/Locust, Docker/local Trivy, official QA/judge
  LLMs, LongMemEval-M and competitor engines remain **BLOCKED** as recorded in
  Phase 85 and `bench/benchmark_manifest.json`.
