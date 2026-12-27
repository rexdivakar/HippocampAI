# ADR 0005: Real reranker deadlines and separate evidence-span accounting

Status: Accepted (Phase 32, PR #101)
Date: 2026-12-27

## Context

Two correctness gaps blocked reliable retrieval optimization and benchmark
claims:

1. `Reranker` checked deadlines only around synchronous `model.predict`, so a
   slow model or model load could exceed the caller's request deadline and stall
   retrieval. Concurrent overload could queue unbounded calls.
2. The evaluation harness scored evidence against parent memory/document IDs
   even when retrieval returned a bounded excerpt. A document whose excerpt
   excluded the gold turn could receive full returned-evidence credit.

## Decisions

### Real request deadlines with bounded workers

- Model resolution, loading and prediction execute in a bounded
  `ThreadPoolExecutor(max_workers=rerank_concurrency)`.
- Callers wait for `future.result(timeout=remaining_deadline)` rather than
  blocking on synchronous inference.
- Every submitted task owns its concurrency slot until completion; timeout
  callers raise `RerankTimeoutError` immediately, attempt `future.cancel()`, and
  count already-running abandoned work in `stats()["abandoned"]`. A timed-out
  CPU inference keeps its worker slot until it finishes, preventing unbounded
  abandoned-task growth and providing natural backpressure.
- Queue wait uses the existing bounded queue timeout and shared semaphore.
- Python CPU inference is not safely interruptible; the retriever keeps its
  calibrated pre-rerank fallback and records `rerank_skipped="deadline_timeout"`.
  Cached scores remain valid; partial in-flight result mixing is intentionally
  avoided to prevent mixed score scales.

### Separate evidence accounting and token budgets

- `_score_retrieval` accepts returned texts and reconstructed source spans,
  emitting at each cutoff:
  - `document_recall` against expected memory/document IDs;
  - `turn_recall` / existing `recall` for source evidence mapped to retrieved
    documents;
  - `returned_evidence_recall` and `complete_returned_evidence` requiring the
    exact source-turn text to occur inside the returned excerpt for that
    source's memory ID;
  - session recall/complete session and existing metrics unchanged.
- Per-question `evidence_spans` records exact character offsets of the source
  turn in the ingested memory text and, when present, in the returned excerpt,
  plus retrieval rank and flags. Character offsets are exact; unit/basis are
  explicit.
- `EvalConfig.token_budgets` (default 512/1024/2048/4096/8192) greedily fills
  rank-ordered returned excerpts within each hard token budget and records
  document/turn/returned-evidence/session coverage under that budget in each
  question and in report-level `by_token_budget`.
- Token counting resolves in order: explicit `--answer-tokenizer-model`
  (`answer_model_tokenizer`; load/encode failure is an explicit error) → engine
  embedding tokenizer (`engine_embedding_tokenizer`) → clearly labelled
  `chars_div_4_estimate`. Provenance records method, model and estimated flag.
- QA accuracy remains separately reported from retrieval metrics.

## Consequences

- Rerank deadlines are bounds on caller latency even if a worker keeps running;
  operators can observe `timeouts`/`abandoned`/`inflight` and size concurrency.
- Benchmark reports distinguish "document retrieved" from "gold evidence
  actually returned in the excerpt", exposing context-budget losses previously
  hidden by parent-ID scoring.
- Reports are larger due to evidence spans/token budgets; this is required
  evidence, not optional metadata.
