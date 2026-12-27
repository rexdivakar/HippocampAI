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
| B-1 | Stage-level profiling on LongMemEval/LoCoMo/BEIR; flamegraphs/CPU/memory/P50-P95-P99; cold/warm | **IN PROGRESS** | Retrieval has Prometheus stage timers and historical Phase A–F profiling; fresh profiling artifacts on actual datasets are not yet published. Local profile showed reranker + Qdrant + embedding dominate CPU latency. |
| B-2/3/4 | Adaptive multi-stage retrieval, calibrated rerank budgets, vector/lexical optimization | **PENDING** | Phase 31 established rerank-heavy defaults; Pareto re-tuning with held-out calibration and smaller budgets is next. |
| B-5 | Reranker budgets 5/10/15/20/25/40/60, quantized ONNX/OpenVINO/CPU-GPU, microbatching, score fusion | **PENDING / PARTIAL** | ONNX backend currently blocked locally by incompatible `optimum`/`transformers` import; torch INT8 dynamic quantization unsupported on Apple arm64; calibration data exists but has not been re-tuned on held-out data. |

## Phase C — Advanced memory architecture

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| C-1 | Canonical hierarchical indexing (raw evidence → turns → sessions → facts/entities/events/semantic/procedural/summaries) with parent-child provenance and incremental deletion/backfill | **DONE/IN PROGRESS (PR #102)** | `Memory.hierarchy`/payload `hierarchy` in `hierarchy/__init__.py`: deterministic memory root, session parent node, exact-offset turn/chunk spans with SHA-256 hashes, graph/layer links, content-indexing policy; create/update rebuild, deletion follows payload, `get_memory_hierarchy`/`backfill_hierarchy` with paginated idempotent backfill; retrieval selects compact span and expands adjacent parent context within budget. Remaining: explicit external child-collection multi-vector storage/summary nodes and scale tests. |
| C-2 | Fix long-document loss from 128-token embedding window, 1000-char graph cap, 2000-char categorization prefix; chunking/multi-vector/hierarchical summaries | **PARTIAL (PR #102)** | Full raw/lexical text retained and recorded in `content_indexing`; full-text categorization restored; span-first excerpts cover late evidence via hierarchy. Dense embedding still uses configured model window (`EMBED_MAX_SEQ_LENGTH=128` default) and graph extraction remains bounded (`GRAPH_EXTRACTION_MAX_CHARS=1000`), documented as derived-index tradeoffs; multi-vector/chunk embeddings and chunk-index ablation pending. |
| C-3 | Multi-hop/temporal reasoning, decomposition, aliases, relative dates, TMR, evidence-aware MMR | **PARTIAL** | Phase 31 session-neighbor boost, temporal timestamps in ingested text, TMS/bitemporal foundations, and hybrid retrieval exist; query decomposition/entity expansion/temporal ordering/MMR are not complete. |
| C-4 | Selective retention/consolidation/forgetting quality | **PARTIAL** | Existing retention/TMS/consolidation safeguards/tests continue; new scale/long-term quality evaluations pending. |
| C-5 | Budget-aware independent context assembly with configurable 512–8192 budgets; QA at each budget | **DONE/PARTIAL (PR #102)** | `ContextAssembler` selects hierarchy span excerpts within hard remaining budget (after optional summarization), labels excerpts vs complete memory, supports timestamps/provenance/citations, explicitly flags conflicting memories, and enforces total token budget; harness measures coverage at 512–8192 budgets. QA accuracy at each budget remains blocked on answer/judge model. |

## Phase D — Faster ingestion and operational simplicity

| ID | Requirement | Status | Notes |
| --- | --- | --- | --- |
| D-1 | Profile write pipeline; batched embeddings/upserts/lexical/transaction; async ingestion accepted-vs-searchable latency; durability | **IN PROGRESS** | Phase 31 optimizations achieved 80.98 rec/s LongMemEval / 177 LoCoMo (preliminary); durable async queue and transaction batching/partial-failure recovery extensions pending. |
| D-2 | Standalone/production/enterprise topology evaluation without breaking guarantees | **PARTIAL** | Existing CI core-compose, SQLite default, optional PG/Redis/Celery, backups/restore tests retained; new enterprise/quota/scale validation pending. |

## Phase E — Complete industry-standard benchmarks

| Dataset / suite | Status | Blocker / next command |
| --- | --- | --- |
| LongMemEval-S full retrieval (Phase 31 preliminary) | **DONE (preliminary)** | Rerun on clean commit after Phase A/B changes; QA/judge blocked by missing answer model credentials. |
| LongMemEval-M | **BLOCKED/PENDING** | Dataset not downloaded locally; need official pinned file/checksum + full run. |
| LoCoMo full retrieval (Phase 31 preliminary) | **DONE (preliminary)** | End-to-end official QA blocked by missing LLM judge/answer credentials. |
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
| Publish JSON/CSV/MD/dashboard/provenance/per-question/costs/blocked statuses | **PARTIAL** | Phase 31 summary artifacts + Phase 26 full artifacts exist; new clean-commit recertification and per-question full publication follow-up; new harness includes richer evidence spans/token budgets. |
| Failed/threshold-not-met status explicit | **DONE** | Gates fail closed; Phase 31 negative results and target misses explicitly documented. |

## Phase I/J — Acceptance criteria and final execution

| Item | Status | Notes |
| --- | --- | --- |
| Retrieval targets | **PARTIAL** | Phase 31: LoCoMo Recall@5 68.48% / multi-hop 40.21% passed required; LongMemEval 93.74%/complete 88.3/89.36, SciFact native nDCG <0.75, LoCoMo 68.48% <75% stretch/required target remain unmet. |
| Performance targets | **FAIL/PENDING** | Phase 31: LongMemEval P95 433 ms / ingestion 81/s / LoCoMo P95 103 ms vs targets 100 ms / 100/s / 50 ms; context 4,043 tokens meets 8k but not 4,096 stretch on LongMemEval (4042.9 already ≤4096). |
| Competitive superiority / Pareto | **BLOCKED/PENDING** | Requires competitor runs and QA model; no claim without matched evidence. |
| Final clean-commit rerun, docs, review findings, deliverables | **IN PROGRESS** | This checklist is continuously updated; PR #101 covers Phase A/B reliability/evidence; remaining phases continue in follow-up PRs. |
