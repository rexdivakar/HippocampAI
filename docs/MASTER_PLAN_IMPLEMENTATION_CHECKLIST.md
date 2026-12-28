# Master implementation plan checklist (base `main` at `f865da4` Phase 37 merged; earlier phases from `417d4a0`)

Statuses: **DONE** (implemented + tested/measured), **IN PROGRESS** (partial),
**BLOCKED** (external requirement), **PENDING** (not started); Phase 38 section
also uses the plan's explicit status vocabulary: **NOT STARTED**, **IN
PROGRESS**, **IMPLEMENTED**, **TESTED**, **MEASURED**, **PASS**, **FAIL**,
**BLOCKED**.

Base audit for Phase 38: `f865da4d75a89b07bff7c3c99ad467efbc00d5f6` (PR #106).
See the Phase 38 update section at the end for reconciled statuses, evidence and
external blockers.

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

## Phase 38 update — security, scalable spans, recovery, retrieval intelligence and certification (`9a8714c`)

Clean engine commit `9a8714c` (`dirty=False`); certification-artifacts/latency
commit `3d06f44`; branch `phase38-security-scalable-spans` based on `f865da4`.

| Requirement | Status | Evidence / notes |
| --- | --- | --- |
| 38.1 Query planner CodeQL #21/#22 bounded linear parsing + configurable query/token limits | **PASS / IMPLEMENTED / TESTED** | `retrieval/query_plan.py` entity/clause/simple-and parsing replaced with explicit bounded linear scanners; query char/token limits clip end-to-end; REST/MCP reject over-budget queries (400/ToolError); adversarial 200K-char/Unicode/nested-punctuation/repetition/malformed-identifier tests in `tests/test_phase38_security_correctness.py`; source asserts former ambiguous regex names absent. Remote CodeQL re-scan must confirm alerts closed after PR push. |
| 38.2 Span-index consistency, durable checkpoints/outbox/fencing/retries/reconciliation/deletion verification | **IMPLEMENTED / TESTED / MEASURED local** | `QdrantSpanVectorIndex` tenant-filtered Qdrant ANN collection + `SpanIndexStateStore` scoped SQLite state/outbox; contiguous change-log sync with CAS/fencing leases; retries/dead-letter/operator retry; verified deletions/no resurrection for tombstoned/absent parents; hard-forget outbox scrub; model/dimension signature reset; collection-recreation invalidation; failure/retry/tombstone/dead-letter/cross-tenant tests. Lifecycle wired SDK/async REST/service/MCP; startup reconciliation + readiness status. Full-dataset span-vector enabled-vs-disabled measurement and >100K scale **NOT STARTED/PENDING**. |
| 38.3 Security audit (entry points, limits, authz, isolation, SSRF, redaction, hard forgetting, restore) | **IMPLEMENTED / TESTED / PARTIAL** | Existing security suites retained; added query/text budgets REST/SDK/MCP, validation 400 instead of 500, backup/restore derived-state invalidation (auth-only restore still invalidates supplied derived span state), model signature mismatch, hard-forget scrub, tenant isolation/no-resurrection tests. Remote cloud/Sonar/dependency audit and branch-protection authorization remain **BLOCKED** (no external credentials/permissions); no unresolved local high-priority finding. |
| 39.1 Replace unbounded SQLite span vector search with tenant-filtered Qdrant ANN | **IMPLEMENTED / TESTED** | Production default `SPAN_VECTOR_BACKEND=qdrant`; legacy `SpanVectorIndex` deprecated test/small-scale fallback only (`ENABLE_SPAN_VECTORS=false` default); named-vs-dedicated collection tradeoff documented in ADR 0011 (dedicated collection chosen for payload/index isolation). |
| 39.2 Canonical hierarchical memory, child vectors, parent hydration, multi-span evidence | **IMPLEMENTED / TESTED / PARTIAL** | Existing canonical hierarchy preserved; Qdrant child-span offsets/SHA/model provenance and parent hydration; authoritative preferred span ranges pack multi-span excerpts in retriever/context assembler within hard budget; summary-node multi-vector and semantic/late-chunking certification **NOT STARTED/PENDING**. |
| 39.3 Incremental backfill, resumable reindex, model migration, health diagnostics, orphan/deletion recovery | **IMPLEMENTED / TESTED / PARTIAL** | Span index rebuild/reset/reconcile/status/collect-deletion verification, collection-recreation invalidation, model signature checks; existing embedding shadow migration manager retained. Large-scale orphan/health drill **PENDING**. |
| 39.4 Unified engine parity (SDK/async/service/local/remote/REST/MCP) | **IMPLEMENTED / TESTED** | `SpanIndexSettings`/`EngineSettings`/`build_span_vector_index` shared; client/service/async REST/MCP parity covered by contract/settings tests and existing cross-interface matrix; deletion callbacks scrub shared client derived state. |
| 40.1 True multi-hop retrieval: independent subquery + entity-conditioned second hop + evidence fusion | **IMPLEMENTED / TESTED / PARTIAL FAIL** | Bounded independent subquery embeddings/searches, pronoun/entity variants, alias-resolved second hop, normalized RRF with provenance, alias bonus; comparison queries without decomposition skip duplicate entity+query variants. Measured LongMemEval R@5 0.9501→0.9522, LoCoMo multi-hop 0.3569→0.3580; still below 0.50 target; LoCoMo overall recall slight non-material -0.0016. |
| 40.2 Candidate generation/fusion/failure distinction | **IMPLEMENTED / TESTED / PARTIAL** | Candidate generation improved; failure accounting remains per-question retrieval metrics; QA-generation failure separation blocked on answer/judge LLM. |
| 40.3 Evidence completeness (multi-span, provenance, targeted context) | **IMPLEMENTED / PARTIAL FAIL** | Multi-span preferred ranges/context packer/provenance; LME complete evidence@5 0.9085 PASS, complete session@5 0.8915 FAIL, returned-evidence complete@5 0.4468 FAIL; LoCoMo complete evidence@5 0.5666. Full evidence targets unmet; no metric redefinition. |
| 40.4 Context intelligence/budgets/tokenizer | **IMPLEMENTED / MEASURED / BLOCKED QA** | Existing 512–8192 budget accounting + answer tokenizer harness retained; multi-span budget retry; QA accuracy across budgets **BLOCKED** (no LLM credentials). |
| 41.1 P95 90.2→207.1 reproduction, controlled CPU/MPS/load/queue/init/stages | **MEASURED / TESTED / PARTIAL FAIL** | `bench/latency_breakdown.py` + JSON artifacts: auto/MPS P95 70.1–71.6 ms, explicit CPU P95 162.6 ms, CPU+load 156.2 ms, cold vs warm, stage breakdown, rerank predict/queue stats; full clean LME P95 218.2 ms remains FAIL; causes separated (device ~1 vs ~4.9 ms/pair; production-scale state/tail) but no full-scale causal fix yet. |
| 41.2 Adaptive profiles FAST/BALANCED/DEEP/AUTOMATIC | **IMPLEMENTED / TESTED / MEASURED** | Existing profiles + selective comparison-only deeper rerank; fast skips expansion/rerank; query limits; controlled/profile tests pass. Dedicated all-profile high-scale latency matrix **PENDING**. |
| 41.3 Reranker optimization/calibration/backends | **IMPLEMENTED / MEASURED / PARTIAL** | Actual BEIR SciFact held-out calibration (500 docs; fit45/threshold15/heldout30; threshold 0.65, selection precision 1.00 at 33.3% skip, held-out Brier 0.1985/ECE 0.2548); gating opt-in skip 9/16 calls (140 vs 320 pairs, median 150.7→47.9 ms) in controlled run; ONNX/CoreML/OpenVINO **BLOCKED/non-dominant on Apple arm64**. |
| 41.4 Search/storage optimization, zero full-corpus scans | **IMPLEMENTED / TESTED / PARTIAL** | `MAX(rowid)` eviction check; precompiled patterns/hints; linear identifier scanner differential tests; shallow categorizer copy; batch tombstone precheck/light digests; span sync/outbox indexing; full corpus scans remain limited to explicit bootstrap/rebuild; formal LME ingestion 97.9 rec/s (FAIL final clean; intermediate identical ingestion code 102.2) vs Phase37 83.0; LoCoMo 250.7 PASS; P95/scale still pending. |
| 42.1 Write pipeline / searchable ingestion throughput | **IMPLEMENTED / MEASURED / PARTIAL** | LME 97.9 rec/s final (intermediate 102.2), LoCoMo 250.7 rec/s; searchable records tracked separately from queued; more throughput needed for LME >=100 stable. |
| 42.2 True atomic PostgreSQL batch mutations | **IMPLEMENTED / TESTED local PG / BLOCKED CI confirm** | `PostgresMutationStore` one-transaction fenced batch begin/complete with sorted advisory locks, validation rollback, idempotent retry; `tests/test_phase38_postgres_batch.py` passed on local disposable PG; CI PostgreSQL service confirmation required on PR. |
| 42.3 Durable async ingestion/backpressure/quotas/DLQ | **PARTIAL / PENDING** | Existing durable job queue/checkpoints/retries retained; accepted-vs-searchable async ingestion throughput and per-tenant quotas not newly implemented; **PENDING**. |
| 42.4 Standalone/distributed topology preserved | **PASS (preserved)** | No mandatory new infrastructure; Qdrant span index is opt-in; SQLite standalone and PostgreSQL distributed paths preserved; migrations additive/none. |
| 43.1–43.5 Lifecycle retention/consolidation/TMS/feedback/verifiable forgetting | **PARTIAL / TESTED forgetting** | Existing lifecycle/TMS/feedback suites retained; Phase 38 adds verified child-span deletion/no-resurrection/hard-forget outbox scrub + restore safety tests. New lifecycle quality/scale evaluations **PENDING/BLOCKED QA**. |
| 44.1 Actual memory/reasoning datasets | **MEASURED LongMemEval-S/LoCoMo; BLOCKED others** | Clean `9a8714c` full runs above; LongMemEval-M/MemoryAgentBench QA/RULER full **BLOCKED** (data/judge/credentials); official QA/abstention **BLOCKED**. |
| 44.2 BEIR/MTEB | **PARTIAL / BLOCKED** | SciFact actual local data used for calibration subset; full SciFact native quality gate retained prior; NFCorpus/FiQA/MTEB **BLOCKED** (missing datasets/packages). |
| 44.3 Vector/system benchmarks | **BLOCKED** | VectorDBBench/ANN-Benchmarks/k6/Locust/SWE-bench unavailable locally; benchmark-specific latency harness added but not a substitute; no fabricated claims. |
| 44.4 Competitor comparisons (Mem0, Graphiti/Zep, LangGraph, Letta, Cognee, MemOS, Supermemory) | **BLOCKED** | Packages/services/credentials unavailable locally; existing adapters retained; no matched runs or claims. |
| 44.5 Metrics/artifacts/dashboard/provenance | **IMPLEMENTED / MEASURED** | Raw per-question reports gz, summary CSV, condensed metrics JSON, Markdown, dashboard JSON/CSV/MD, calibration artifact hashes/splits, controlled latency artifacts; honest negative statuses. Cost/resource matrix and confidence intervals retained where available; QA metrics null. |
| 45.1 Scale 1K–10M & concurrency 1–256 | **BLOCKED/PENDING** | Dedicated capacity unavailable; no extrapolated claims. |
| 45.2 Chaos/fault/restore | **PARTIAL / TESTED local** | Span outbox failure/retry/dead-letter/lease/CAS/fencing/reconciliation/tombstone/no-resurrection/hard-forget/restore invalidation tests; PostgreSQL local rollback; large-scale crash/network/disk chaos not run (capacity). |
| 45.3 Observability/diagnostics | **PARTIAL** | Stage metrics + readiness/status/outbox counts + controlled latency JSON; existing structured logging/redaction; full OpenTelemetry/Prometheus dashboards/scale telemetry pending. |
| 45.4 CI/CD gates/branch protection | **PARTIAL / BLOCKED remote** | Existing workflows/gates retained; remote branch-protection and CodeQL/Sonar scheduled confirmation require repository admin/cloud permissions; not bypassed. |

### Phase 38 clean-commit acceptance summary (`9a8714c`, `dirty=False`)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | Status |
| --- | ---: | ---: | --- |
| Recall@5 | 0.9522 (PASS >=0.95) | 0.6103 (FAIL >=0.75; multi-hop 0.3580 FAIL >=0.50) | mixed |
| Recall@20 | 0.9925 (PASS >=0.99) | 0.6813 | LME PASS |
| Complete evidence@5 | 0.9085 (PASS >=0.90) | 0.5666 | LME PASS |
| Complete session@5 | 0.8915 (FAIL >=0.92) | 0.7957 | FAIL |
| Returned-evidence complete@5 | 0.4468 (FAIL separate 0.90) | 0.5666 | FAIL |
| Mean context tokens | 3949.9 (PASS <=4096) | 490.9 | PASS |
| P50/P95 ms | 83.5/218.2 (FAIL <=100) | 49.8/61.2 (FAIL <=50) | FAIL |
| Ingestion rec/s | 97.9 (FAIL >=100; intermediate identical-ingestion 102.2) | 250.7 (PASS >=200) | mixed |
| Failed queries/samples | 0/0 | 0/0 | PASS |
| Calibration actual SciFact held-out | 30 held-out, Brier 0.1985, ECE 0.2548, threshold 0.65 (selection precision 1.00/33.3% skip) | — | measured, modest honest |
| Controlled auto MPS P95 | 70.1 ms (5-sample diagnostic subset) vs explicit CPU 162.6 ms | — | diagnostic |

Validation: full local suite **1427 passed, 30 skipped, 0 failed** on final
engine HEAD (including metadata restore fix `eca412e`; benchmark-certified
retrieval/ingestion code commit `9a8714c`), ruff/mypy clean on 255 source files,
and local PostgreSQL batch integration test passed with disposable PG. External
blockers above remain explicit; certification is not complete.

## Phase 46–60 update — span correctness, benchmark integrity and final certification (`66fa604`, `93242ad`)

Base: `660d484` (Phase 38 merged). Stacked branches:
`phase46-48-span-retrieval-correctness` (`93242ad`),
`phase58-60-benchmark-certification` (`66fa604` + certification docs commit).
Artifacts: `docs/benchmarks/phase60-certification/`; charts `docs/assets/charts/`;
narrative `docs/PHASE46_60_EVIDENCE_AND_CERTIFICATION.md`; progress
`docs/PHASE46_60_OVERNIGHT_PROGRESS.md`. Status vocabulary below is explicit
IMPLEMENTED/TESTED/MEASURED/PASS/FAIL/BLOCKED/PENDING.

| Requirement | Status | Evidence / notes |
| --- | --- | --- |
| 46.1 Background bounded span sync / no full rebuild on recall / explicit readiness / fallback | **IMPLEMENTED / TESTED** | `_SpanSyncScheduler` coalesces bounded per-scope tasks with write-version priority/step budget; background default; sync/off/wait-timeout controls; parent fallback; `indexing_status`/`span_index_status` readiness/lag/outbox/sync/rebuild; tests `test_phase46_span_correctness.py`; full suite passes. Full span-enabled scale performance still pending (small ablation shows regression). |
| 46.2 Streaming rebuild with durable progress/pause/resume/cancel/partial failure | **IMPLEMENTED / TESTED** | Qdrant offset pagination + bounded span/char batches; durable `span_rebuild_jobs` cursor/progress; tests cover page/batch bounds, pause/resume/cancel, failure resume; observable progress. >100K large-scale rebuild drill pending capacity. |
| 46.3 Generation-aware fencing / stale-worker protection / tombstone recheck / old generation cleanup | **IMPLEMENTED / TESTED** | Schema v2 `index_generation`; unpublished/published CAS pointer; lease renewal + pre-mutation validation; parent/tombstone recheck after embed; tests stale/competing worker, kills before/after upsert, expired leases, concurrent hard delete, obsolete cleanup; all clean commit. |
| 46.4 Shared PostgreSQL coordination for multi-instance generations | **IMPLEMENTED / TESTED local PG** | `PostgresSpanCoordination` + coordinated store table lazy additive; local disposable PG tests conflict rejection/shared visibility pass; CI PG confirmation pending PR checks. |
| 47.1 Span-enabled vs disabled/parent-child ablations | **PARTIAL / MEASURED small diagnostic / FAIL performance-quality** | 10-sample LME diagnostic under `span_ablation/`: disabled R@5 1.0/returned 0.80/104.7 rec/s vs Qdrant span 1.0/0.20/12.6 rec/s/P95 6.6s and SQLite 1.0/0.20/15.9 rec/s/P95 1.6s. Reveals severe preferred-span excerpt truncation and write/search overhead; span vectors remain disabled default; full span-enabled certification pending. |
| 47.2 Complete returned-evidence multi-span packing | **IMPLEMENTED / MEASURED / FAIL target** | Query-aware bounded non-contiguous span packing + exact-slice/gap provenance; 15 tests; clean LME returned complete@5 **0.4468→0.6149 (+16.8pt)**, recall 0.5819→0.7167; target >=0.90 still FAIL. |
| 47.3 Long-document indexing limits | **PARTIAL / PENDING** | Full raw evidence retained; span-first excerpts and bounded graph extraction retained; summary multi-vector/long-boundary audit not completed. |
| 47.4 Span retrieval across modes | **PARTIAL / PENDING** | Span search remains bounded for hybrid/vector; ablation showed current quality/latency issues; graph/identifier/temporal span integration not expanded. |
| 48.1/48.4 Query planning, multi-hop, LoCoMo recovery | **IMPLEMENTED / MEASURED / TARGET FAIL** | Phase31→35 depth regression root cause isolated; possessive normalization added; aggregation facets opt-in (full diagnostic negative 0.6055/P95 131ms disabled); collection weights optional (facts 1.25 mixed 0.6112/multi-hop 0.352/P95 64ms default 1.0); clean LoCoMo R@5 0.6066/multi-hop 0.3581 vs 0.75/0.50 FAIL; LME R@5 0.9529 PASS. Further candidate generation/embedding/reranker work required. |
| 48.2 Adaptive graph traversal filters/budgets | **IMPLEMENTED / TESTED** | `GraphRetriever` relation/confidence/valid-time/recorded-time `as_of`/fanout/deadline filters + telemetry + tenant/cycle bounds; `test_phase48_graph_temporal.py`; full adversarial graph benchmark pending. |
| 48.3 Temporal memory correctness | **IMPLEMENTED / TESTED** | Historical bitemporal revision preserves old valid interval/new effective time and history; existing temporal suites retained; timezone/relative-date benchmark pending. |
| 49.1–49.4 Latency optimization | **PARTIAL / FAIL target** | Clean LME P50/P95 78.1/203.8 ms (improved from 83.5/218.2, P95 target <=100 FAIL); LoCoMo 47.3/61.7 ms (P95 <=50 FAIL). Phase38 controlled MPS/CPU/gating diagnostics remain; no new full-workload stage profile/held-out cap sweep completed. |
| 50.1–50.4 Ingestion/resource efficiency | **IMPLEMENTED / PARTIAL / MEASURED** | Single categorizer token pass + batch completion JSON reparse removal; clean LME **101.8 rec/s** (PASS >=100), LoCoMo **256.9 rec/s** (PASS >=250); zero failures. Separate accepted/durably-stored/searchable async stages, per-tenant quotas/backpressure/DLQ, batch child-span write optimization **PENDING**. |
| 51 Lifecycle quality | **PENDING** | Existing retention/consolidation/TMS/forgetting suites retained; no new multi-week simulated quality evaluation. |
| 52 End-to-end QA certification | **BLOCKED** | No answer/judge LLM credentials/local runtime; official QA/abstention numbers null; exact prerequisites and command in narrative. No fabrication. |
| 53 Industry benchmarks | **PARTIAL / BLOCKED** | Actual full LongMemEval-S/LoCoMo + local BEIR SciFact slice gate PASS; LongMemEval-M, MemoryAgentBench QA, NFCorpus/FiQA/MTEB/RULER/SWE-bench blocked missing datasets/judge/packages. |
| 54 Competitor adapters/runs | **BLOCKED / PARTIAL** | Mem0/Zep/LangGraph adapters and Graphiti script present; packages/credentials/services unavailable; Letta/MemOS/Cognee/Supermemory no verified adapter; no claims. Exact prerequisites in narrative/README. |
| 55 Scale/concurrency | **PARTIAL synthetic microbench / BLOCKED large tiers** | Labelled synthetic `scalable_retrieval`: 1K docs cached P95 2.09ms/518qps; 10K P95 3.71ms/297qps; 100K–10M + concurrency 128–256 blocked capacity/time (manual workflow exists). |
| 56 Reliability/security | **IMPLEMENTED / TESTED / PARTIAL** | CodeQL #18 fixed (raw resource_id removed from plain audit log; regression tests); span recovery/fencing/tombstone/hard-delete/PG local tests; full suite pass; large-scale network/disk/process chaos not run; remote re-scan pending. |
| 57 Observability | **IMPLEMENTED / TESTED / PARTIAL** | Bounded-label Prometheus metrics/helpers (readiness/lag/outbox/dead-letter/rebuild/sync/rerank skips/candidates/DB/ingestion/lifecycle/deletion failures) wired + tests; monitoring guide/alerts; external stack validation pending. |
| 58.1 Harness timeout isolation | **IMPLEMENTED / TESTED** | Shared bounded timeout pool, queue bound/abandoned stats/provenance; tests pass. |
| 58.2 Gate/protocol/workflow correctness | **IMPLEMENTED / TESTED local** | Explicit shared-depth protocol label; finite/completeness/identity/count/failure/token/QA-identity gate checks; explicit `threshold-not-met`/`failed-quality` gate status; nightly fallback removed; local LME gate threshold-not-met and BEIR slice gate PASS; actionlint/YAML pass; remote CI execution pending. |
| 58.3 CI completeness | **PARTIAL / BLOCKED remote** | Existing unit/integration/security/benchmark workflows retained; remote events/cloud/Sonar scheduled runs need push/permissions; main branch protection currently no required checks/reviews. |
| 59 Infrastructure simplicity/maintainability | **IMPLEMENTED / PARTIAL** | Added modular `span_index_postgres.py`; docs/config/migra cleanup; no speculative rewrites; dead-code/dependency audit partial. |
| 60 Final certification/competitive readiness/cleanup/README charts | **IMPLEMENTED / MEASURED / PARTIAL FAIL** | Clean `66fa604` full LME/LoCoMo + fresh BM25 baselines + charts embedded in README; artifacts/dashboard/gates/raw gz; docs/checklist/changelog updated; disposable services stopped; unmet targets explicit; external blockers documented. |

### Phase 46–60 clean-commit acceptance summary (`66fa604`, `dirty=False`)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | Status |
| --- | ---: | ---: | --- |
| Recall@5 | **0.9529** (PASS >=0.95) | **0.6066** (FAIL >=0.75; multi-hop **0.3581** FAIL >=0.50) | mixed |
| Recall@20 | **0.9925** (PASS >=0.99) | **0.6785** | LME PASS |
| Complete evidence@5 | **0.9085** (PASS >=0.90) | **0.5631** | LME PASS |
| Complete session@5 | **0.8915** (FAIL >=0.92) | **0.7963** | FAIL |
| Complete returned-evidence@5 | **0.6149** (FAIL >=0.90; +16.8pt vs Phase38) | **0.5631** | FAIL |
| Mean context tokens | **3947.9** (PASS <=4096) | **490.5** | PASS |
| P50/P95 ms | **78.1/203.8** (FAIL <=100) | **47.3/61.7** (FAIL <=50) | FAIL |
| Ingestion rec/s | **101.8** (PASS >=100) | **256.9** (PASS >=250) | PASS |
| Failed queries/samples | **0/0** | **0/0** | PASS |
| Controlled BM25 baseline Recall@5 (fresh same commit, Track A) | 0.9180 (P95 9.1ms, 5586 rec/s) | 0.4853 (P95 5.2ms, 224126 rec/s) | separate Track A reference; engine wins recall, loses latency/throughput |
| Span small diagnostic (10 LME samples) | disabled 0.20→qdrant/sqlite 0.20 returned complete@5 regression / huge latency | — | FAIL diagnostics; span vectors disabled default, full certification pending |

Validation final stack: full local suite **1482 passed, 24 skipped, 0 failed**
(1506 collected with disposable PG enabled); ruff/mypy/actionlint clean; local
LME gate explicit threshold-not-met; local BEIR slice gate PASS; local PG batch
+ coordination tests pass. Remaining misses/blockers above stay explicit; no
fabricated claims. Full narrative:
[`PHASE46_60_EVIDENCE_AND_CERTIFICATION.md`](archive/phases/PHASE46_60_EVIDENCE_AND_CERTIFICATION.md).

## Phase 61–70 update — recovery, benchmark integrity, retrieval/span/lifecycle hardening, reliability and final certification

Base: `main` `5465e00`; PR #112 (`phase61-recover-pr109-changes`) merged
(`2e60400`) and Phase 62–70 work stacked on `phase62-70-production-optimization`.
Evidence artifacts:
`docs/benchmarks/phase62-70-certification/`, charts `docs/assets/charts/`,
narratives `docs/PHASE66_BENCHMARK_PROTOCOLS.md`,
`docs/PHASE67_COMPETITOR_READINESS.md`, `docs/PHASE68_SCALE_CONCURRENCY.md`,
`docs/PHASE69_RELIABILITY.md`, `docs/PHASE62_70_CERTIFICATION.md`, and
`docs/PHASE61_70_PRODUCTION_CHECKLIST.md`.

| Phase / requirement | Status | Evidence / notes |
| --- | --- | --- |
| 61 Recover missing PR #109 changes + security CI | **IMPLEMENTED / TESTED** | PR #112 cherry-picked PR #109 files onto latest main preserving PR #111; verified gitleaks false-positive fingerprints + explicit ignore path; local gitleaks history clean; PR #112 merged remotely (`2e60400`). |
| 62 Benchmark integrity | **IMPLEMENTED / TESTED** | Provenance config/dataset/model/deps/hardware/git; evaluation classes; strict finite/denominator/QA/failure/coverage and nested category gates; always-publish failure artifacts; workflows fail gates without shell swallowing; `test_phase62_benchmark_integrity.py` 66 targeted pass. |
| 63 Span indexing performance/correctness | **IMPLEMENTED / TESTED / MEASURED** | Bulk per-scope Qdrant span batching/outbox/cleanup, parent version/digest validation, generation fencing, evidence-preserving preferred span packing; 6 tests; 10-sample ablation removed 6s rebuild (Qdrant P50/P95 127.8/191.9 ms vs 6202/6603), quality matched disabled, ingestion 13.8–15.7 vs 101.6 rec/s; span vectors remain default disabled. |
| 64 Multi-hop retrieval intelligence | **IMPLEMENTED / TESTED / MEASURED** | Adaptive uncertainty-gated rerank escalation (max 32, deadline-aware), fuzzy/punctuation entity aliases, ISO date temporal matching, comparison variants; negative default/facet/neighbor/context/always-expand changes reverted; 3 tests + 66 targeted; final clean LoCoMo multi-hop 0.3706 (up from 0.3581), overall 0.6117; latency/ingestion tradeoff reported. |
| 65 Lifecycle intelligence | **IMPLEMENTED / TESTED / PARTIAL** | Dedup self/survivor safety, conflict polarity/word boundaries, TMS update/forget cleanup, bitemporal isolation/as-of/valid-time, staged purge namespaces, raw delete/hard-forget tombstones, resurrection rejection, safe access tracking, feedback cache validation, retention parity, user export/forget; 13 tests + broad suites. Remaining gaps: connected-orphan graph components, true append-only bitemporal history, repeated decay compounding, some procedural/episodic nuances. |
| 66 Industry benchmarks/protocols | **IMPLEMENTED / TESTED / PARTIAL BLOCKED** | Resources + measured token/cost accounting + CSV scopes; protocol registry verified LongMemEval/LoCoMo/BEIR/MemoryAgentBench/LongMemEval-M/RULER; full BEIR SciFact BM25 5,183/300 verified; MemoryAgentBench local parquet loaders verified (evidence labels absent upstream); QA judge, LongMemEval-M, official MemoryAgentBench/BEIR leaderboard/RULER scoring blocked. |
| 67 Competitor evaluation | **IMPLEMENTED / TESTED / BLOCKED external** | Pinned Mem0/Zep/LangGraph/Graphiti adapters + blocked Letta/MemOS/Cognee/Supermemory; `python -m bench.eval.engines status\|protocol`; 11 tests; all optional competitors BLOCKED/blocked_unverified locally (packages/credentials/services missing); no scores fabricated. |
| 68 Performance engineering | **IMPLEMENTED / TESTED / MEASURED / BLOCKED stretch** | 1K/10K/100K cached P50/P95 2.45/2.82, 4.19/5.23, 22.50/26.10 ms; QPS 395.8/235.0/43.9; 100K first-build P95 366.6 ms, peak RSS 708.6 MB; concurrency 1/10/50/100 zero errors, ~252–260 QPS flat; 1M–10M + real HTTP k6/Locust blocked locally with reproduction instructions (no estimates). |
| 69 Production reliability/deployment | **IMPLEMENTED / TESTED / PARTIAL** | Qdrant degraded recall fallback, Redis startup/mid-flight cache outage fallback, PG auth fail-open/fail-closed, bounded scheduler/job-queue backpressure, mutation-store restart durability/idempotent replay, corrupt backup rejection, Prometheus→OTLP metrics export with redaction/finite/zero/failure handling; 13 tests + 62 targeted; actionlint/zizmor/gitleaks/pip-audit clean runtime; Docker/trivy/live OTLP collector blocked locally. |
| 70 Final certification/PR delivery | **IMPLEMENTED / TESTED / MEASURED / PARTIAL** | Clean `6965dc8` (`dirty=False`) full LME/LoCoMo/BEIR-native + fresh BM25 baselines; dashboard/gates/raw artifacts/README charts refreshed; full unit suite `1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`; ruff/mypy clean; actionlint/zizmor/gitleaks clean; clean runtime pip-audit 0 vulns. Remaining target misses (LME complete-session/returned-evidence/context/latency/ingestion; LoCoMo overall/multi-hop/P95/ingestion; BEIR native adapted below dense/hybrid historical) and all external blockers explicit. |

### Phase 61–70 clean-commit acceptance summary (`6965dc8`, `dirty=False`)

| Metric | LongMemEval-S full 500 | LoCoMo full 1,986 | BEIR SciFact full native |
| --- | ---: | ---: | ---: |
| Recall@5 | **0.9512** (PASS >=0.95) | **0.6117** (FAIL >=0.75; multi-hop **0.3706** FAIL >=0.50) | **0.7329** |
| Recall@20 | **0.9914** (PASS >=0.99) | **0.6894** | **0.8602** |
| nDCG@10 | 0.9267 | 0.5593 | **0.6776** |
| Complete evidence@5 | **0.9085** (PASS >=0.90) | **0.5682** | 0.7100 |
| Complete session@5 | **0.8915** (FAIL >=0.92) | **0.7998** | — |
| Complete returned-evidence@5 | **0.6191** (FAIL >=0.90) | **0.5682** | — |
| Mean context tokens | **4216.6** (FAIL <=4096) | **495.7** | 5929.5 |
| P50 / P95 ms | **91.3 / 139.1** (P95 FAIL <=100) | **56.9 / 75.6** (P95 FAIL <=50) | **149.5 / 207.4** |
| Ingestion rec/s | **77.5** (FAIL >=100) | **243.7** (FAIL >=250) | **21.4** |
| Failed queries / samples | **0 / 0** | **0 / 0** | **0 / 0** |
| Evaluation class | full_certification | full_certification | full_certification |

Same-commit Track A controlled BM25 baselines (separate): LongMemEval-S R@5
0.9180/R@20 0.9809/nDCG 0.8928/P95 9.2 ms/5573.9 rec/s; LoCoMo R@5 0.4853/
R@20 0.6358/nDCG 0.4232/P95 5.4 ms/218,961 rec/s; BEIR SciFact R@5 0.7226/
R@20 0.8259/nDCG 0.6645/P95 176.5 ms/39,821 rec/s. Native engine wins memory
benchmark recall/evidence and fresh BEIR native nDCG (0.6776) beats BM25
(0.6645) but remains below historical dense/hybrid controls (0.7200/0.7199);
latency/ingestion tradeoff remains explicit.

Gates: LongMemEval full `threshold-not-met` (complete-session/returned-evidence),
LoCoMo full `threshold-not-met` (overall/multi-hop), BEIR SciFact BM25 required
`PASS`, BEIR SciFact native full optional `PASS` (adapted protocol). Validation:
`1489 passed, 21 skipped, 70 deselected, 0 failed (8m21s)`; ruff/mypy/actionlint/zizmor/gitleaks clean; clean locked
runtime pip-audit 0 unallowlisted vulnerabilities (122 deps). External blockers
(QA judge, LongMemEval-M, MemoryAgentBench QA, official BEIR/RULER,
competitors, 1M–10M/HTTP load, Docker/trivy/live OTLP, remote CI/CodeQL/Sonar/
branch protection) remain explicit; no fabricated claims.

## Phase 71–80 update — docs modernization, automation, benchmark publishing, security, retrieval optimization, certification, production reliability and final delivery

Base: `main` `2e60400` (PR #112 merged). Six independent logical PRs target
`main` directly (no stacked feature-branch ancestry); merge order, PR links,
before/after, files, evidence and blockers are maintained in
[`PHASE71_80_PRODUCTION_CHECKLIST.md`](PHASE71_80_PRODUCTION_CHECKLIST.md).
Detail reports: [`PHASE76_RETRIEVAL_OPTIMIZATION.md`](PHASE76_RETRIEVAL_OPTIMIZATION.md),
[`PHASE77_BENCHMARKS.md`](PHASE77_BENCHMARKS.md),
[`PHASE78_COMPETITOR_EVALUATION.md`](PHASE78_COMPETITOR_EVALUATION.md),
[`PHASE79_PRODUCTION_READINESS.md`](PHASE79_PRODUCTION_READINESS.md).

| Phase / requirement | Status | Evidence / notes |
| --- | --- | --- |
| 71 README/docs redesign | **IMPLEMENTED / TESTED** | Concise README (172 lines/~934 words/6 badges) with verified SDK/REST quickstart, requirements/first-run downloads, capabilities, Mermaid architecture, benchmark summary, deploy/community links; canonical docs index and archive separation; zero broken links/anchors. |
| 72 Docs correctness/automation | **IMPLEMENTED / TESTED** | Schema-generated `docs/CONFIGURATION.md`, docs link/anchor checker, quickstart execution in CI with Qdrant readiness wait, wheel import smoke, corrected constructor/API examples and stale counts/defaults; `test_phase72_documentation.py` 6 tests. |
| 73 Canonical index/archive | **IMPLEMENTED / TESTED** | Category docs index; historical phase reports archived with non-current banner; provenance/trace redirect pages; current vs historical distinction tested. |
| 74 Benchmark publishing | **IMPLEMENTED / TESTED** | Explicit manifest, deterministic SHA-256 SVGs/namespace, provenance timestamps not mtimes, repo-relative paths, gate-derived thresholds, blocked comparison footer, compact README summary + detailed benchmark page charts; `test_phase74_benchmark_publishing.py` 5 tests. |
| 75 Security/CI closure | **IMPLEMENTED / TESTED / PARTIAL** | Three verified gitleaks false positives fingerprinted narrowly (no scan bypass); Sonar quality gate waits/enforces; Gitleaks/Actionlint/Zizmor/pip-audit/Trivy remain blocking; local gitleaks clean, actionlint/zizmor clean, clean locked runtime pip-audit 0 unallowlisted vulns; remote Sonar/CI confirmation pending. |
| 76 Retrieval/ingestion optimization | **IMPLEMENTED / TESTED / PROFILE-BOUNDED** | U.S./ISO temporal matching, query-plan-aware automatic profile depth, opt-in bounded candidate pruning (default 0) with breakdown metrics, deterministic stub profile artifact (unpruned P50/P95 5.1/5.5ms -> pruned 1.49/1.75ms; top-5 identical on stub), batch/hydration and span concurrency/rebuild/deletion/stale-generation/tenant/parent-fallback regressions; `ENABLE_SPAN_VECTORS=false` retained. |
| 77 Benchmark certification/metrics | **IMPLEMENTED / TESTED / PARTIAL / UNMET** | P99 propagation into JSON/CSV/Markdown/CI/dashboard; explicit LME/LoCoMo engineering target gates + LoCoMo complete-evidence regression gate; nightly LoCoMo engineering gate enforced; clean `6965dc8` metrics retained; proposed targets FAIL/unresolved; QA/judge/LME-M/MemoryAgentBench/RULER/BEIR leaderboard blocked with no fabrication. |
| 78 Competitor evaluation readiness | **IMPLEMENTED / TESTED / BLOCKED** | Version-pinned adapter/probes Mem0/Zep/LangGraph/Graphiti/Letta/MemOS/Cognee/Supermemory; Blocked/unverified statuses with exact prerequisites; protocol/engine status JSON artifacts; no competitor scores claimed. |
| 79 Production reliability | **IMPLEMENTED / TESTED / PARTIAL** | Empty admin service removed; Celery worker/beat healthchecks; periodic expired-lease recovery + fencing; bounded pending queue (`JOBS_MAX_PENDING`) with backpressure; multi-store backup/restore checksum preflight/Qdrant snapshot HTTP transfer/derived invalidation/graph restore; MCP `get_memory` + parity matrix; extras validation; outage/backpressure/scale regressions; coverage below targets, scale/load/Docker/Trivy/OTLP blockers explicit. |
| 80 Final validation/PR delivery | **IMPLEMENTED / TESTED / PARTIAL** | Full unit/docs/security/benchmark/performance evidence recorded in checklist; six independent PRs targeting `main` merged in dependency order; final `main` verified to contain all completed changes. External blockers and unmet criteria remain explicit. |

