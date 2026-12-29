# Phase 96 Performance Evidence

All runs are local Apple M2 Pro (16 GB), real local Qdrant 1.20.4, fresh
disposable SQLite state/collections, `LLM_PROVIDER=none`,
`ENABLE_TELEMETRY=false`, `ENABLE_SPAN_VECTORS=false`, `CACHE_BACKEND=local`,
`EMBED_DEVICE=mps`, `RERANK_DEVICE=mps`, `TOKENIZERS_PARALLELISM=false`.

## Clean full LongMemEval-S default optimization run (`3e28666`, code `a0fb14e`)

Command template:

```bash
PYTHONPATH=$REPO/src:$REPO \
python -m bench.eval.run_eval --dataset longmemeval --path "$DATA_DIR/longmemeval.json" \
  --engine hippocampai --no-qa --cutoffs 1,5,10,20 --stats-samples 1000 \
  --ingest-batch-size 128 --ingest-mode session --result-label adapted \
  --fairness-track B_native_memory_engine --evaluation-class full_certification \
  --output "$OUT_DIR/longmemeval_full_default/run" --seed 0
```

Measured (`run.md` copied alongside):

- Recall@5 0.9533, Recall@20 0.9935, nDCG@10 0.9282
- Complete evidence@5 0.9106, complete returned evidence@5 0.9085, complete session@5 0.8936
- Mean context tokens 3204.3
- P50 / P95 / P99 = 81.3 / 143.9 / 193.4 ms
- Ingestion 100.8 records/s (23,867 records in 236.7 s; 0 failures)
- Phase 92 baseline: R@5 0.9533, P95 153.0 ms (repeat 127.2), ingestion 79.6 rec/s (repeat 83.0)
- Unchanged targets remaining unmet: engineering R@5 >= 0.97, complete session@5 >= 0.95, P95 <= 100 ms, ingestion >= 200 rec/s.

## Rejected fast-ceiling ablation (clean code `533b8ac`, opt-in `RERANK_FAST_MAX_LENGTH=64`)

- Recall@5 0.9441, Recall@20 0.9935, complete evidence@5 0.8957, complete returned evidence@5 0.8936, complete session@5 0.8830
- P50 / P95 / P99 = 75.7 / 131.5 / 186.3 ms; ingestion 100.2 rec/s
- Required full LongMemEval quality gates regressed, so default remains unset; documented in `docs/PHASE96_RETRIEVAL_PERFORMANCE.md`.

## Full LoCoMo-S regression run (default optimization code; `run.md` copied alongside)

Result numbers are recorded in `docs/PHASE96_RETRIEVAL_PERFORMANCE.md` addendum and the copied `locomo_full_default.md` report. No threshold was changed.
