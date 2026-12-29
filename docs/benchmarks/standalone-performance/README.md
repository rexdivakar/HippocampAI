# Standalone performance follow-up artifacts

These clean-commit standalone runs are published **separately** from the
`08cf295` full-dataset comparison. They are not pooled into the primary
comparison because their engine commits differ; the retrieval configuration is
otherwise equivalent (same embedding/reranker models, ingestion mode, cutoffs,
batch size and token budgets; collection names differ). All runs are local Apple
M2 Pro (16 GB), local Qdrant 1.20.4, fresh disposable SQLite state/collections,
`LLM_PROVIDER=none`, `ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`,
`CACHE_BACKEND=local`, `EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`,
`TOKENIZERS_PARALLELISM=false`.

## Authoritative clean-run provenance

| Run | Report commit (clean) | Role | Metrics |
| --- | --- | --- | --- |
| LongMemEval-S optimized default | `db2cfe0cdebd56454905123683bc17c13758590b` | Optimized default; equivalent config to primary | `longmemeval_default_metrics.json`, `longmemeval_default.raw.json.gz`, `longmemeval_full_default.md` |
| LoCoMo optimized default | `76e4c1cb97f4c5244acfc7a8285af960a5450ce6` | Optimized default; equivalent config to primary | `locomo_default_metrics.json`, `locomo_default.raw.json.gz`, `locomo_full_default.md` |
| LongMemEval-S fast-ceiling-64 ablation | `533b8ac2f70e5e61e67452bcb698781c335404fc` | Rejected ablation; opt-in only, excluded from evolution chart | `longmemeval_fast64_rejected_metrics.json`, `longmemeval_fast64_rejected.raw.json.gz`, `longmemeval_full_fast64.md` |

**Provenance reconciliation:** the clean full-run report provenance is
authoritative for each artifact above. Earlier narrative references such as
`a0fb14e` and `3e28666` were development snapshots on the same workstream and
do not match the clean full-run report commits; they are not silently combined
with the `08cf295` comparison. The copied raw `.json.gz` and metric JSON copies
replace local absolute paths with `$TMP`/`$REPO` placeholders and omit the
branch metadata; metric values are unchanged and checksums of the
sanitized copies are recorded in each metrics file.

## Headline measurements

- **LongMemEval-S default (`db2cfe0`, 500 questions):** Recall@5 0.9533,
  Recall@20 0.9935, complete evidence@5 0.9106, complete returned evidence@5
  0.9085, complete session@5 0.8936, P50/P95/P99 81.3/143.9/193.4 ms,
  ingestion 100.8 records/s. LongMemEval Recall@5/complete evidence gates pass;
  engineering complete-session@5, P95 <=100 ms and ingestion >=200 rec/s
  remain **FAIL/UNMET**.
- **LoCoMo default (`76e4c1cb`, 10 conversations / 1,986 QA):** Recall@5 0.6120,
  Recall@20 0.6882, multi-hop Recall@5 0.3651, complete evidence@5 0.5682,
  complete session@5 0.7962, P50/P95/P99 35.1/48.3/87.0 ms, ingestion 257.2
  records/s. LoCoMo P95 <=50 ms and ingestion >=250 rec/s pass; recall,
  multi-hop, complete evidence and complete session targets remain
  **FAIL/UNMET**.
- **Fast-ceiling-64 ablation (`533b8ac`, `RERANK_FAST_MAX_LENGTH=64`):**
  Recall@5 0.9441, complete evidence@5 0.8957, P95 131.5 ms, ingestion 100.2
  records/s. Required full LongMemEval quality gates regressed, so the default
  remains unset; opt-in only and excluded from default evolution/longevity
  claims.

The primary full-dataset artifacts remain in
[`docs/benchmarks/full-dataset-eval/`](../full-dataset-eval/README.md); the
generated publication and gate outcomes are in
[`docs/benchmarks.md`](../../benchmarks.md) and
[`docs/benchmarks/METHODOLOGY.md`](../../benchmarks/METHODOLOGY.md).
