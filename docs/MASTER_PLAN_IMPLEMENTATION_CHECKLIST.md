# Master implementation plan checklist (base `main` at `417d4a0`)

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
| A-2 | Separate document/session/turn/returned-span evidence metrics; offsets; token-budget coverage; answer-model tokenizer; QA separated | **DONE (PR #101)** | Harness now emits `document_recall`, `turn_recall`, `returned_evidence_recall`, `complete_returned_evidence`, `complete_evidence`, `session_recall`, `complete_session`, per-question `evidence_spans` with character offsets in ingested/returned text, top-level/ by-question token-budget coverage (512–8192 default), configured `--answer-tokenizer-model` with explicit failure, and labeled fallback methods. A document whose excerpt excludes gold evidence does not receive returned-evidence credit. |
| A-3 | Mutation consistency, lifecycle, durable checksums/checkpoints for global jobs, hard deletion/restart/fault tests | **DONE/PARTIAL (PR #103)** | Existing Phase 8/27 mutation coordination, locks, lexical recovery, reconciliation, forgetting layers remain covered by prior suites. Global dedup/consolidation/TTL-expiration/decay tasks now commit per-user checkpoints in existing `lifecycle_state` (`job_checkpoints`), skip completed users on restart, retry pending users after per-user failures or hard aborts, persist accumulated stats, and only mark complete when all users finish (`tests/test_phase34_job_checkpoints.py`, ADR 0007). Remaining: multi-process concurrent-worker kill/restart and large-scale certification under Phase G. |

## Phase B — Ultra-low-latency retrieval

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| B-1 | Stage-level profiling on LongMemEval/LoCoMo/BEIR; flamegraphs/CPU/memory/P50-P95-P99; cold/warm | **PARTIAL (PR #104)** | Phase 35 stage profiling on actual datasets records steady-state breakdown in `docs/PHASE35_RETRIEVAL_LATENCY_AND_PAYLOAD_OPTIMIZATION.md`: LongMemEval embedding ~7-9 ms, vector+tenant-lexical search ~6-8 ms, rerank 20 pairs ~40-62 ms, deterministic excerpts ~3-4 ms, client overhead ~3-6 ms; LoCoMo embedding ~6-9 ms, search ~8-12 ms, rerank ~15-25 ms. Cold first query includes lazy model load (documented). Flamegraph/CPU/memory/P99 artifacts across BEIR and fast/deep profiles still pending. |
| B-2/3/4 | Adaptive multi-stage retrieval, calibrated rerank budgets, vector/lexical optimization | **PARTIAL/DONE (PR #104)** | Fixed inverted Qdrant payload hydration; tenant-token FTS index (LongMemEval lexical search ~55 ms -> ~0.1-5 ms); compact lexical snapshots (no duplicated text/hierarchy); write-path lexical checkpoints eliminate cold first-query scroll; deterministic final-only excerpts; balanced cap 20 / tok64 / top80 / query cap 160 with quality-depth override; profile/auto/deep/fast routing and calibrated gate remain. Full held-out adaptive gating recalibration and remaining query-shape optimization pending. |
| B-5 | Reranker budgets 5/10/15/20/25/40/60, quantized ONNX/OpenVINO/CPU-GPU, microbatching, score fusion | **BLOCKED/PARTIAL (PR #104)** | Configurable balanced cap/query cap/document preview budgets with measured LongMemEval/LoCoMo Pareto; smaller L-2/TinyBERT/L-4 and two-stage Tiny->L-6 measured but do not dominate quality/latency. ONNX legacy torch export succeeds but ORT CPU is 1.2-1.9 s/60 pairs (CoreML fails dynamic shapes; ~0.73 s fixed 32x128); `optimum` import fails against transformers 5.27.1 (`get_parameter_dtype`/`is_offline_mode`); torch INT8 unsupported on Apple arm64. OpenVINO not installed. Held-out gate recalibration and quantized/GPU backend remain blocked/pending. |

## Phase C — Advanced memory architecture

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| C-1 | Canonical hierarchical indexing (raw evidence → turns → sessions → facts/entities/events/semantic/procedural/summaries) with parent-child provenance and incremental deletion/backfill | **DONE/IN PROGRESS (PR #102)** | `Memory.hierarchy`/payload `hierarchy` in `hierarchy/__init__.py`: deterministic memory root, session parent node, exact-offset turn/chunk spans with SHA-256 hashes, graph/layer links, content-indexing policy; create/update rebuild, deletion follows payload, `get_memory_hierarchy`/`backfill_hierarchy` with paginated idempotent backfill; retrieval selects compact span and expands adjacent parent context within budget. Remaining: explicit external child-collection multi-vector storage/summary nodes and scale tests. |
| C-2 | Fix long-document loss from 128-token embedding window, 1000-char graph cap, 2000-char categorization prefix; chunking/multi-vector/hierarchical summaries | **PARTIAL (PR #102/#104)** | Full raw/lexical text retained and recorded in `content_indexing`; full-text categorization restored; span-first deterministic excerpts cover late evidence via hierarchy without lazy payload fetch. LongMemEval returned-span evidence is still 0.5840 recall / 0.4468 complete (gold turn text often outside 1,800-char excerpt of multi-turn sessions); dense embedding still uses model window and graph extraction bounded. Multi-vector/chunk embeddings and multi-span evidence retrieval pending. |
| C-3 | Multi-hop/temporal reasoning, decomposition, aliases, relative dates, TMR, evidence-aware MMR | **PARTIAL** | Phase 31 session-neighbor boost, temporal timestamps in ingested text, TMS/bitemporal foundations, and hybrid retrieval exist; Phase 35 default depth reduces LoCoMo multi-hop Recall@5 to 0.3274 (0.4021 at quality-depth cap60). Query decomposition/entity expansion/temporal ordering/MMR are not complete and remain a major recall gap. |
| C-4 | Selective retention/consolidation/forgetting quality | **PARTIAL** | Existing retention/TMS/consolidation safeguards/tests continue; new scale/long-term quality evaluations pending. |
| C-5 | Budget-aware independent context assembly with configurable 512–8192 budgets; QA at each budget | **DONE/PARTIAL (PR #102)** | `ContextAssembler` selects hierarchy span excerpts within hard remaining budget (after optional summarization), labels excerpts vs complete memory, supports timestamps/provenance/citations, explicitly flags conflicting memories, and enforces total token budget; harness measures coverage at 512–8192 budgets. QA accuracy at each budget remains blocked on answer/judge model. |

## Phase D — Faster ingestion and operational simplicity

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| D-1 | Profile write pipeline; batched embeddings/upserts/lexical/transaction; async ingestion accepted-vs-searchable latency; durability | **PARTIAL (PR #105)** | Phase 36 optimizations: atomic batch mutation transactions (`begin_create_operations_batch`/`complete_operations_batch`), single-snapshot reuse, empty-tenant dedup early exit via filtered count, prompt-injection prefilter, telemetry-gated creation events; write-path lexical checkpoints from Phase 35. Preliminary full runs: LongMemEval ingestion 72.0 -> **88.1 rec/s** (<100 target still FAIL; gap 11.9/s), LoCoMo 156.8 -> **191.1 rec/s** (PASS); local 20-sample probe 103.8/s. Residual cost: growing Qdrant payload/index, dual FTS5 inserts, graph extraction, embeddings; async durable queue/accepted-vs-searchable latency and further batch write optimization pending. |
| D-2 | Standalone/production/enterprise topology evaluation without breaking guarantees | **PARTIAL** | Existing CI core-compose, SQLite default, optional PG/Redis/Celery, backups/restore tests retained; new enterprise/quota/scale validation pending. |

## Phase E — Complete industry-standard benchmarks

| Dataset / suite | Status | Blocker / next command |
| --- | --- | --- |
| LongMemEval-S full retrieval (Phase 35 preliminary) | **DONE (preliminary)** | Full 500: Recall@5 0.9537 / Recall@20 0.9918 / complete session@5 0.9000 / complete evidence@5 0.9128 / returned-span 0.5840 recall (complete 0.4468); P50/P95 71.7/93.6 ms; context 3947.6 tokens; ingestion 72.0 rec/s; zero failures. Clean-commit rerun and QA/judge (missing credentials) pending. |
| LongMemEval-M | **BLOCKED/PENDING** | Dataset not downloaded locally; need official pinned file/checksum + full run. |
| LoCoMo full retrieval (Phase 35 preliminary) | **DONE (preliminary)** | Full 1,986: Recall@5 0.5894 (quality-depth override ~0.6858) / multi-hop 0.3274 / Recall@20 0.6506 / complete evidence@5 0.5469; P50/P95 43.4/48.9 ms (CI upper 50.31); context 482.9; ingestion 156.8 rec/s; zero failures. Official QA blocked by missing credentials. |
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
| Publish JSON/CSV/MD/dashboard/provenance/per-question/costs/blocked statuses | **PARTIAL (PR #104)** | Phase 35 artifacts include full Markdown/CSV/summary CSV/condensed metrics JSON + provenance/per-question retrieval diagnostics under `docs/benchmarks/phase35-certification/`; Phase 31/26 artifacts retained. Clean-commit recertification, raw per-question full JSON publication and cost artifacts follow up. |
| Failed/threshold-not-met status explicit | **DONE** | Gates fail closed; Phase 31 negative results and target misses explicitly documented. |

## Phase I/J — Acceptance criteria and final execution

| Item | Status | Notes |
| --- | --- | --- |
| Retrieval targets | **PARTIAL/FAIL (Phase 35 preliminary)** | LongMemEval Recall@5 0.9537 (>=0.95 PASS), Recall@20 0.9918 (>=0.99 PASS), complete evidence@5 0.9128, complete session@5 0.9000 (<0.92 FAIL), returned-span evidence 0.5840/0.4468 (FAIL 0.90). LoCoMo Recall@5 0.5894 (<0.75 target and <0.60 Phase 31 required; default depth tradeoff) / multi-hop 0.3274 (<0.50), quality-depth override Recall@5 ~0.6858 at ~99 ms P95. SciFact native nDCG gate unchanged (0.75 slice). Clean commit recertification pending. |
| Performance targets | **PARTIAL (Phase 36 preliminary)** | LongMemEval P50/P95 66.7/90.2 ms (<=100 PASS), context 3948.5 tokens (<=4096 PASS), ingestion 88.1 rec/s (>=100 FAIL, improved from 72.0). LoCoMo ingestion 191.1 rec/s (>=100 PASS); LoCoMo P95 43.4/48.9 ms in Phase 35 PASS nominal, but Phase 36 unchanged-retrieval rerun measured 53.0/81.1 ms (MPS/environment variance, documented honestly). Fast/deep/research profile P95 matrix and clean-commit recertification pending. |
| Competitive superiority / Pareto | **BLOCKED/PENDING** | Requires competitor runs and QA model; no claim without matched evidence. |
| Final clean-commit rerun, docs, review findings, deliverables | **IN PROGRESS** | PRs #101/#102/#103/#104 cover reliability/evidence, canonical hierarchy/context, durable job checkpoints and retrieval latency/payload/tenant-FTS optimization; working-tree preliminary artifacts published; clean-commit recertification, official QA, competitors, large scale and remaining Phase C/D/F/G items continue. |
