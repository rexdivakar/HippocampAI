# Master implementation plan checklist (base `main` at `f20aeec`; earlier phases from `417d4a0`)

Statuses: **DONE** (implemented + tested/measured), **IN PROGRESS** (partial),
**BLOCKED** (external requirement), **PENDING** (not started).

Base audit: `main` at `417d4a0` (PRs #98–#100 merged). No open PRs at start.
Phase 31 measured baseline remains preliminary working-branch evidence; a fresh
clean-commit baseline rerun is tracked under Phase J.

## Phase A — Critical correctness and production reliability

| ID | Requirement | Status | Evidence / notes |
| --- | --- | --- | --- |
| A-1 | Real request-level reranker deadlines, bounded workers/queues, overload backpressure, abandoned-inference protection | **DONE (PR #101)** | `Reranker._predict` now runs model load + inference in a bounded `ThreadPoolExecutor`, waits with the real request deadline/timeout, returns `RerankTimeoutError` promptly, keeps timed-out workers occupying concurrency slots until completion, and exposes `abandoned`/`inflight`/`timeouts` stats; retriever falls back to calibrated pre-rerank order. Tests: slow inference, queue saturation/recovery, retriever timeout fallback. |
| A-1b | Partial reranking results where safe / cooperative cancellation / process isolation | **PARTIAL** | Cached scores remain reused; in-flight Python CPU inference cannot be safely killed and is bounded rather than forcibly cancelled; process isolation not implemented (documented tradeoff). |
| A-2 | Separate document/session/turn/returned-span evidence metrics; offsets; token-budget coverage; answer-model tokenizer; QA separated | **DONE (PR #101 + Phase 37)** | Harness emits document/turn/session/returned-evidence metrics, per-question offsets, token-budget coverage, configured answer tokenizer and labeled fallback. Phase 37 fixed `_token_budget_coverage` to score all selected documents at the actual cutoff and validate/trim against exact serialized `- <text>` context (`serialized_context_tokens`, `context_tokens_within_budget`, `selected_results_cutoff`; `tests/test_phase37_correctness.py`). |
| A-3 | Mutation consistency, lifecycle, durable checksums/checkpoints for global jobs, hard deletion/restart/fault tests | **DONE/PARTIAL (PR #103 + Phase 37)** | Phase 37: lexical checkpoints advance only via atomic contiguous mutation events with document/checkpoint rollback and CAS conflict handling; write-path finalize proof requires complete event history + local doc IDs + Qdrant count; spawn-safe multiprocess/restart/gap/out-of-order/delete/crash tests; batch completion idempotency/atomic lease validation, coordinator fallback compensation, partial Qdrant write completion/reconciliation tests. Remaining: true PostgreSQL transactional batch mutations (per-item compensated fallback retained), large-scale fault certification. |

## Phase B — Ultra-low-latency retrieval

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| B-1 | Stage-level profiling on LongMemEval/LoCoMo/BEIR; flamegraphs/CPU/memory/P50-P95-P99; cold/warm | **PARTIAL (PR #104)** | Phase 35 stage profiling on actual datasets records steady-state breakdown in `docs/PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md`: LongMemEval embedding ~7-9 ms, vector+tenant-lexical search ~6-8 ms, rerank 20 pairs ~40-62 ms, deterministic excerpts ~3-4 ms, client overhead ~3-6 ms; LoCoMo embedding ~6-9 ms, search ~8-12 ms, rerank ~15-25 ms. Cold first query includes lazy model load (documented). Flamegraph/CPU/memory/P99 artifacts across BEIR and fast/deep profiles still pending. |
| B-2/3/4 | Adaptive multi-stage retrieval, calibrated rerank budgets, vector/lexical optimization | **PARTIAL/DONE (PR #104 + Phase 37)** | Phase 35 fixed inverted payload hydration, tenant-token FTS, compact snapshots, final-only deterministic excerpts, balanced cap20/tok64/top80/query-cap160 with explicit quality override. Phase 37 adds deterministic query planner (clause/compare decomposition, entities, temporal/update cues), selective deeper rerank only for explicit comparison queries (decomposed conjunctive queries expand lexical/dense query text at balanced depth), lexical BM25 max-normalized exact+stem fusion (fixes common-token double counting), knowledge-update recency floor, absolute-date bonus, and opt-in child-span vector index. Session-neighbour candidate expansion regressed LoCoMo and remains off. Full held-out adaptive recalibration and remaining query-shape gaps pending. |
| B-5 | Reranker budgets 5/10/15/20/25/40/60, quantized ONNX/OpenVINO/CPU-GPU, microbatching, score fusion | **BLOCKED/PARTIAL (PR #104 + Phase 37)** | Configurable budgets/Pareto measured; `Reranker.preload()` and Phase 37 `MemoryClient.preload_reranker()` readiness helper; existing deadline/queue/preload tests green; held-out pre-rerank calibration artifact (35 held-out validation samples, Brier 0.0686, ECE 0.1524) retained. ONNX/CoreML/OpenVINO quantized backends remain blocked/measured non-dominant (torch INT8 unsupported Apple arm64); actual-data held-out recalibration pending. |

## Phase C — Advanced memory architecture

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| C-1 | Canonical hierarchical indexing (raw evidence → turns → sessions → facts/entities/events/semantic/procedural/summaries) with parent-child provenance and incremental deletion/backfill | **DONE/IN PROGRESS (PR #102 + Phase 37)** | Canonical `hierarchy` payload spans/offsets/SHA-256, backfill/delete, context excerpts retained. Phase 37 adds opt-in tenant-scoped SQLite `SpanVectorIndex` (exact cosine child-span vectors, batch embed, provenance, delete/bootstrap/event-sync maintenance, missing-parent hydration) and preferred multi-span excerpts preserving exact source slices (`char_ranges`/`multi_span_joined`) with tests. Remaining: scale/large-corpus span-vector benchmark and summary-node multi-vector certification. |
| C-2 | Fix long-document loss from 128-token embedding window, 1000-char graph cap, 2000-char categorization prefix; chunking/multi-vector/hierarchical summaries | **PARTIAL (PR #102/#104 + Phase 37)** | Full raw/lexical text retained; full-text categorization; deterministic span-first excerpts; optional child-span vectors select multi-span evidence. LongMemEval returned-evidence complete@5 is 0.4447 in the Phase 37 clean run (long assistant turns exceed the 1800-char excerpt) and parent dense embedding still bounded by model window; full-dataset opt-in span-vector measurement pending. |
| C-3 | Multi-hop/temporal reasoning, decomposition, aliases, relative dates, TMR, evidence-aware MMR | **PARTIAL (Phase 37)** | Deterministic `query_plan` decomposition/comparison/entity/alias/temporal/update analysis, selective rerank depth, lexical expansion, absolute-date temporal bonus, knowledge-update recency, evidence-aware diversity helper; lexical BM25 fusion improved LoCoMo Recall@5 0.5914 -> 0.6119 and multi-hop 0.3274 -> 0.3569. Still below 0.75/0.50 targets; multi-hop evidence across distant turns needs candidate coverage; session-neighbour expansion measured regression and remains off. |
| C-4 | Selective retention/consolidation/forgetting quality | **PARTIAL** | Existing retention/TMS/consolidation safeguards/tests continue; new scale/long-term quality evaluations pending. |
| C-5 | Budget-aware independent context assembly with configurable 512–8192 budgets; QA at each budget | **DONE/PARTIAL (PR #102)** | `ContextAssembler` selects hierarchy span excerpts within hard remaining budget (after optional summarization), labels excerpts vs complete memory, supports timestamps/provenance/citations, explicitly flags conflicting memories, and enforces total token budget; harness measures coverage at 512–8192 budgets. QA accuracy at each budget remains blocked on answer/judge model. |

## Phase D — Faster ingestion and operational simplicity

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| D-1 | Profile write pipeline; batched embeddings/upserts/lexical/transaction; async ingestion accepted-vs-searchable latency; durability | **PARTIAL (PR #105 + Phase 37)** | Phase 36/37 batched durable mutations, snapshot reuse, empty-tenant dedup exit, telemetry-gated events, ASCII prompt-injection fast path, precompiled categorizer patterns + shared lowercase pass. Clean Phase 37: LoCoMo ingestion 214.6 rec/s (>=200 PASS); LongMemEval 83.0 rec/s (>=100 FAIL, improved from 72.0 Phase 35 but below Phase 36 88.1 within environment variance). Async durable queue/accepted-vs-searchable latency and growing Qdrant/graph/embedding costs remain P1 gaps. |
| D-2 | Standalone/production/enterprise topology evaluation without breaking guarantees | **PARTIAL** | Existing CI core-compose, SQLite default, optional PG/Redis/Celery, backups/restore tests retained; new enterprise/quota/scale validation pending. |

## Phase E — Complete industry-standard benchmarks

| Dataset / suite | Status | Blocker / next command |
| --- | --- | --- |
| LongMemEval-S full retrieval (Phase 37 clean preliminary) | **DONE (clean preliminary)** | Commit `f49dffe` dirty=False full 500: Recall@5 0.9501 / Recall@20 0.9904 / complete evidence@5 0.9064 / complete session@5 0.8894 / returned-evidence complete@5 0.4447; P50/P95 70.8/207.1 ms; context 3947.5 tokens; ingestion 83.0 rec/s; zero failures. QA/judge blocked (no credentials); LongMemEval-M dataset missing. |
| LongMemEval-M | **BLOCKED/PENDING** | Dataset not downloaded locally; need official pinned file/checksum + full run. |
| LoCoMo full retrieval (Phase 37 clean preliminary) | **DONE (clean preliminary)** | Commit `f49dffe` dirty=False full 1,986: Recall@5 0.6119 / multi-hop 0.3569 / Recall@20 0.6809 / complete evidence@5 0.5682; P50/P95 44.5/54.6 ms; context 491.2; ingestion 214.6 rec/s; zero failures. Official QA blocked; 0.75/0.50 and P95 <=50 targets missed (Phase35 nominal 48.9 variance documented). |
| MemoryAgentBench four competencies | **PARTIAL/BLOCKED** | Loader/conflict smoke exists; full competency data and QA judge blocked. |
| BEIR SciFact / NFCorpus / FiQA | **PARTIAL** | SciFact BM25/native slice gates exist; full SciFact native nDCG target and NFCorpus/FiQA need datasets/runs. |
| MTEB / RULER / ANN-Benchmarks / VectorDBBench / k6 / Locust / SWE-bench Verified | **BLOCKED** | External packages/datasets/credentials/dedicated hardware unavailable; optional-suite status artifacts name blockers and commands. |

## Phase F — Competitive evaluation

| Competitor / track | Status | Blocker |
| --- | --- | --- |
| Mem0 OSS, LangGraph Store, Graphiti/Zep existing adapters | **PARTIAL** | Adapter/workflow exist; weekly/manual comparison requires credentials/services and matched runs. |
| Letta, MemOS, Cognee, Supermemory | **BLOCKED** | Packages/credentials/verified APIs unavailable locally. |
| Track A/B/C matched comparisons & Pareto frontier | **PENDING/BLOCKED** | Need real competitor runs + answer/judge model; never compare recall to QA accuracy. |

## Phase G — Scalability and production certification

| Requirement | Status | Notes |
| --- | --- | --- |
| 1K/10K/100K/1M/10M scale and concurrency 1–256 | **BLOCKED/PENDING** | Manual workflow exists; dedicated hardware/capacity not available locally for >64/1M/10M. |
| Zero leakage/resurrection/corruption/mutation loss; backup/restore; fault injection | **PARTIAL** | Existing suites cover isolation/forgetting/mutation/backup; new deadline/evidence tests added; large-scale/process-fault certification pending. |

## Phase H — CI/CD and benchmark transparency

| Requirement | Status | Notes |
| --- | --- | --- |
| Streamlined PR pipeline + native actual-dataset regression gate | **DONE** | `benchmark-gates.yml` runs controlled BM25 + native HippocampAI SciFact slice with exact gates. |
| Nightly full benchmarks, weekly comparisons/cloud/Sonar, manual scale | **DONE (workflow); external run blocked** | Workflows restored in PR #99; external cloud/Sonar secrets and scheduled hosted runs not executed locally. |
| Publish JSON/CSV/MD/dashboard/provenance/per-question/costs/blocked statuses | **PARTIAL (PR #104 + Phase 37)** | Phase 37 clean-commit artifacts under `docs/benchmarks/phase37-certification/` include Markdown/CSV/summary CSV/condensed metrics JSON, provenance (`dirty=False`, commit `f49dffe`), dashboard JSON/CSV/Markdown and target statuses; historical Phase 26/31/35/36 artifacts retained. Raw per-question full JSON publication and cost artifacts remain pending. |
| Failed/threshold-not-met status explicit | **DONE** | Gates fail closed; Phase 31 negative results and target misses explicitly documented. |

## Phase I/J — Acceptance criteria and final execution

| Item | Status | Notes |
| --- | --- | --- |
| Retrieval targets | **PARTIAL/FAIL (Phase 37 clean preliminary)** | Commit `f49dffe`: LongMemEval Recall@5 0.9501 (>=0.95 PASS), Recall@20 0.9904 (>=0.99 PASS), complete evidence@5 0.9064 (>=0.90 PASS), complete session@5 0.8894 (<0.92 FAIL), returned-evidence complete@5 0.4447 (separate 0.90 FAIL). LoCoMo Recall@5 0.6119 (<0.75 FAIL; improved from 0.5914), multi-hop 0.3569 (<0.50 FAIL; improved from 0.3274), Recall@20 0.6809, complete evidence@5 0.5682. SciFact native slice gate unchanged (0.75). |
| Performance targets | **PARTIAL/FAIL (Phase 37 clean preliminary)** | Commit `f49dffe`: LongMemEval P50/P95 70.8/207.1 ms (<=100 **FAIL**), context 3947.5 tokens (<=4096 PASS), ingestion 83.0 rec/s (>=100 **FAIL**). LoCoMo ingestion 214.6 rec/s (>=200 PASS); LoCoMo P50/P95 44.5/54.6 ms (<=50 FAIL in this clean run; Phase 35 nominal 48.9 and Phase 36 81.1 document environment variance). Fast/deep/research P95 matrix and dedicated high-scale/GPU certification pending. |
| Competitive superiority / Pareto | **BLOCKED/PENDING** | Requires competitor runs and QA model; no claim without matched evidence. |
| Final clean-commit rerun, docs, review findings, deliverables | **IN PROGRESS (Phase 37)** | Clean-commit (`f49dffe`) full actual-dataset preliminary recertification for Phase 37 with artifacts/dashboard/narrative/migration/changelog/README/checklist updates; full local suite 1413 passed/29 skipped, ruff/mypy clean. Official QA, competitors, 100K-10M/concurrency 128-256, LongMemEval-M, full BEIR and cloud/Sonar scheduled runs remain externally blocked/pending. |
