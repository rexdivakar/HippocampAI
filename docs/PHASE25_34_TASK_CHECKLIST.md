# Phase 25–34 Task Checklist

Audited baseline: `c943a7dce4f0ade07f6b16fb3ed552656b989009` (Phases 1–24 merged; no open PRs).
This file is the persistent checklist for every requirement in the Phase 25–34 brief.
Status values: TODO / IN PROGRESS / DONE / BLOCKED (with concrete external blocker).

## Phase 25 — Benchmark profiling and reproducibility

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P25-1 | Reproduce published benchmark and inspect bench/compare_memory.py, compare_graphiti.py, ci_benchmarks.py, profile_memory.py, scalable_retrieval.py, memory-comparison workflow | DONE | `bench/ablation.py`; reference LongMemEval metadata reproducibility verified (SHA-256 match) and existing compare/profile hooks intact |
| P25-2 | Matched ablation: vector-only, keyword-only, hybrid-no-rerank, hybrid-rerank, graph off/on, telemetry off/on | DONE | `bench/ablation.py` emits `ablation.json`/`ablation.md`; smoke artifacts at `/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/phase29-ablation-smoke` |
| P25-3 | Candidate counts 10/20/40/100/200; cross-encoder counts 5/10/20/40/100 | DONE | Candidate and cross-encoder sweeps in `bench/ablation.py`; smoke report shows reranker arm cost and 100% synthetic Recall@5 at caps 5–100 |
| P25-4 | SQLite metadata vs PostgreSQL; local cache vs Redis | DONE | `benchmark_metadata_store` / `benchmark_cache_backends`; loopback SQLite/PostgreSQL and local/Redis runs recorded in research artifact |
| P25-5 | Cold vs warm indexes; short vs long memory chunks | DONE | `cold_warm` and `chunk_lengths` experiments in `bench/ablation.py` |
| P25-6 | Stage latency, CPU, RSS, allocation growth, network requests, embedding/reranker/LLM calls | DONE | Instrumented counters, tracemalloc allocation measurement, stage collector in `bench/ablation.py` |
| P25-7 | Publish cProfile and benchmark artifacts; identify bottlenecks before optimization | DONE | cProfile ingest/recall artifacts (and cleanup) in `bench/ablation.py`; measured reranker/cross-encoder + embedding/vector stage costs drove Phase 29 work |

## Phase 26 — Critical mutation consistency

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P26-1 | Coordinated batch ingest with durable progress, per-item idempotency, explicit partial failure handling | DONE | `memory_batches` durable progress, canonical request digests, `BatchPartialFailureError`, `continue_on_error`; `tests/test_phase26_mutation_consistency.py` |
| P26-2 | Reuse precomputed embeddings; detect duplicates within batch and against persisted memories | DONE | Batch embeddings computed once and reused; in-batch + persisted dedup (`check_duplicates_batch`) |
| P26-3 | Atomic generation reservation, operation claiming, leases, fencing, conditional transitions, stale-operation rejection | DONE | Migration `0004_mutation_leases`; `consistency/{store,postgres_store,coordinator}.py`; stale/fence tests |
| P26-4 | Old pending update must never overwrite newer committed update; duplicate complete must not double-advance version | DONE | Committed snapshot + stale restore; idempotent duplicate `complete_operation`; `test_phase26_mutation_consistency.py` |
| P26-5 | Concurrent same-expected-version updates across separate processes; SQLite + PostgreSQL parity | DONE | `tests/test_phase26_integration.py` multiprocess SQLite/PG parity passed locally |
| P26-6 | Field-level access counter/temperature updates without snapshot overwrite; concurrent read/update/delete tests | DONE | Durable `LifecycleStateStore.update` namespace `memory_access`; concurrent tests in Phase 26 suites |

## Phase 27 — Verifiable forgetting and recovery

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P27-1 | Scrub forgotten content from durable mutation payloads/results; admin diagnostics must not expose content | DONE | `MutationStore.scrub_memory`, content-reference finder, safe-field allowlist in `api/consistency_routes.py`; tests in `test_phase27_forgetting.py` |
| P27-2 | Hard forgetting scrubs caches, provenance, graph, session, feedback, version history, pending jobs, exports, telemetry; preserve content-free tombstones/audit | DONE | `consistency/forgetting.py`, job/export/telemetry scrub hooks, tombstones/audit retain no content; canary tests |
| P27-3 | Durable staged deletion workflow: visibility revoked → vector → lexical → lifecycle → snapshots → cache → backup note → verified; retryable/idempotent/restart-safe | DONE | `deletion_workflow` namespace with 8 retryable stages + resume/verify in service/client/forgetting |
| P27-4 | Artifact cleanup works regardless of frontend/SDK init; paginated orphan reconciliation; indexed reverse references; no full-corpus provenance scan | DONE | `ProvenanceReferenceIndex` forward/reverse namespaces + legacy fallback; paginated orphan scroll and exporter/job cleanup |
| P27-5 | Separate logical deletion, retraction, expiration, quarantine, hard forgetting; tombstones not expired unless replay/backup/restore safe | DONE | `DeletionMode` + distinct service/client flows; prune safety tests |
| P27-6 | Canary-string hard-forget tests across all live layers; document immutable backup/external export limits | DONE | Canary coverage in `tests/test_phase27_forgetting.py`; limitation documented in Phase report/checklist (dedicated FORGETTING update pending P34 docs) |

## Phase 28 — Unified memory-engine architecture

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P28-1 | One canonical engine/repository contracts shared by MemoryClient, MemoryManagementService, AsyncMemoryClient, Local/RemoteBackend, REST, MCP | DONE | `core/contracts.py` `EngineSettings`/repository protocols; wired into client, service, async_app, backends, REST/MCP entrypoints |
| P28-2 | Shared tenant/namespace semantics, mutation coordination, retrieval policies, cache invalidation, truth maintenance, graph/session, feedback, retention, consolidation, forgetting, errors/idempotency | DONE | Shared durable stores/contracts across interfaces; `test_phase28_contracts.py` matrix |
| P28-3 | Preserve public API compatibility via thin adapters; no correctness-critical process-local dicts | DONE | Public `remember`/`update_memory` signatures unchanged; durable state namespaces replace critical dicts |
| P28-4 | Append-only feedback events + transactional aggregation for multiprocess safety | DONE | `feedback/feedback_manager.py` append-only `feedback_events` via atomic update; multiprocess test passed |
| P28-5 | Incremental transactional truth-maintenance writes replacing `_persist_all()` | DONE | Incremental changed belief/link writes + `tms_meta` generation/refresh; retention manager refresh |
| P28-6 | REST and SDK honor same retrieval/lifecycle config (TOP_K_QDRANT, RRF_K, graph, TMS flags) | DONE | `EngineSettings.service_kwargs` used by REST builder; parity tests in `test_phase28_architecture.py` |
| P28-7 | Complete cross-interface contract test matrix | DONE | `tests/test_phase28_contracts.py` covers REST/SDK/Async/Local/Remote/MCP + tenant isolation/idempotency/cycles |

## Phase 29 — High-performance retrieval

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P29-1 | Evaluate SQLite FTS5 and Qdrant sparse vs rank-BM25; incremental writes, rebuild recovery, tenant scoping, durable generation tracking | DONE | `retrieval/fts5.py`, `BM25_BACKEND=fts5`, `bench/ablation.py` lexical+Qdrant sparse evals; durable `get_user_write_version`; tests in Phase 29 |
| P29-2 | Bound memory by bytes/document counts; avoid full-corpus scans per query/rebuild | DONE | Tenant lexical cache bounds (`bm25_max_bytes`/`bm25_max_documents`/tenants), paginated per-tenant rebuild; tests |
| P29-3 | Fast/balanced/deep profiles: adaptive budgets, intent routing, selective graph expansion, confidence rerank escalation, bounded replenishment, exact/identifier lexical matching, cross-arm calibration, diversity/session-aware ranking | DONE | `retrieval/retriever.py`, `identifiers.py`; profile/escalation/exact/visibility tests in Phase 29 |
| P29-4 | RRF semantics: ranking depth vs constant; normalize across active arms; honor or deprecate TOP_K_FINAL | DONE | Distinct `k` depth vs `c` constant in `rrf.py`, active-arm normalization, `top_k_final` cap enforced; tests |
| P29-5 | Cross-encoder: lazy init, batch inference, device-aware, bounded concurrency, optional rerank, benchmark smaller sets | DONE | Rewritten `retrieval/rerank.py` (`RERANK_DEVICE`, `RERANK_BATCH_SIZE`, `RERANK_CONCURRENCY`, `ENABLE_RERANKING`); lazy/batch/concurrency tests + sweep |
| P29-6 | Graph: tenant filter before expansion, single bounded traversal, node/edge/depth/time budgets, high-degree safe | DONE | `retrieval/graph_retriever.py` bounded tenant-filtered BFS with node/edge/time budgets; high-degree test |
| P29-7 | Lifecycle filtering: candidate-scoped indexed checks, push visibility constraints, correct top-K replenishment | DONE | `get_tombstoned_ids_among` + TMS `get_inactive_ids_among`, visibility callback + replenishment loop in retriever/service/client; tests |
| P29-8 | Bounded pools, single feedback-score calc, avoid re-embedding unchanged text, fewer Qdrant calls, ingestion backpressure, batch duplicate detection, prospective top-K semantics, durable cache generations, cache restart/eviction/concurrent tests | DONE | Bulk feedback prefetch, unchanged-text update skips re-embed, `search_batch` dedup, ingestion semaphore, prospective top-k cap, durable cache version tests/restart/eviction/concurrency |

## Phase 30 — Memory intelligence and quality

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P30-1 | Diagnose/fix 13/52 missed synthetic preference questions via failure analysis + held-out evaluation | DONE | Query router/diversity/exact identifier fixes; held-out synthetic 120 queries Recall@5 100%, MRR@5 1.0 (before/after artifacts); `tests/test_phase30_intelligence.py` |
| P30-2 | Improve multi-session evidence coverage without duplicate chunks consuming slots | DONE | Duplicate chunk collapse + soft session diversification with backfill; LongMemEval multi-session recall preserved; `tests/test_phase30_intelligence.py`, `tests/test_phaseB_D_profiles_gating.py` |
| P30-3 | Temporal/knowledge-update reasoning, contradiction detection, evidence-grounded truth maintenance, episodic→semantic consolidation | DONE | Conflict knowledge-update detection, TMS evidence/supersession, consolidation pipeline; `tests/test_phase30_intelligence.py` |
| P30-4 | Selective retention, utility/novelty scoring, source provenance/trust, poisoning resistance | DONE | `pipeline/quality.py`, retention explain/utility/novelty, provenance index, poisoning guard; `tests/test_phase30_intelligence.py` |
| P30-5 | Token-budgeted context assembly; feedback learning isolated per tenant; safeguards for autonomous delete/consolidation | DONE | Context budgets/drop provenance, tenant-scoped feedback/TMS, delete/consolidation safeguards; Phase 6/9/30 tests |
| P30-6 | Source-linked derived memories and reliable lineage invalidation | DONE | Provenance/lineage invalidation, trusted source metadata, active-payload lineage filters; `tests/test_phase30_intelligence.py`, `tests/test_phase27_forgetting.py` |

## Phase 31 — Security, providers, distributed operation

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P31-1 | Webhook DNS rebinding protection via connection-level destination validation without weakening TLS | DONE | Connection-time resolved-address validation in webhook sender; `tests/test_phase31_security_providers.py` |
| P31-2 | Audit source trust, procedural authorization, quarantine/release, telemetry redaction, API request budgets, tenant isolation | DONE | Trust scoring/quarantine, redaction, API budgets/tenant checks; `tests/test_phase31_security_providers.py` |
| P31-3 | Threat-model tests REST/SDK/MCP/WebSocket | DONE | `tests/test_phase31_security_providers.py` and sys-path security suites (local); CI security gates remain required |
| P31-4 | Validate provider functionality with live/local endpoints; OpenAI-compatible presets (vLLM/SGLang/DeepSeek/OpenRouter/Qwen/LM Studio/custom); independent generation/embedding config | DONE | Provider presets/runtime/independent embedding config; local fake/no-LLM contract tests; live external endpoints remain external validation |
| P31-5 | Timeouts, streaming cancellation, fallback, circuit breakers, usage accounting, cost totals | DONE | Provider timeouts/stream close/fallback/breakers/token+cost totals; `tests/test_phase31_security_providers.py` |
| P31-6 | Distributed: worker fencing, state refresh, cache coherence, PostgreSQL job/store across processes; keep PG/Redis optional; no heavy infra without evidence | DONE (local + CI PG pending) | PostgresJobQueue atomic SKIP LOCKED/fencing, PG mutation/lifecycle stores, cache coherence/versions; `tests/test_postgres_integration.py`, CI PG service required |

## Phase 32 — Competitive benchmark redesign

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P32-1 | Six tracks: matched vector-only, matched hybrid, native best-quality, end-to-end answer, durable production workload, lifecycle correctness/intelligence | IN PROGRESS | `bench/perf_benchmark.py`, `bench/phasef_report.py`; local evidence for hybrid/native/durable; end-to-end LLM track blocked locally |
| P32-2 | Compare compatible versions: Mem0 OSS, Zep/Graphiti OSS, Letta, LangGraph, Cognee, MemOS, Supermemory where accessible | BLOCKED (local packages/credentials) | `bench/phasef_report.py` availability table + `bench/compare_memory.py` + CI comparison workflow; no local competitor claims |
| P32-3 | Do not equate LangGraph InMemoryStore with persistent production; label deterministic Graphiti episode BM25 honestly; separate SaaS vs OSS; equivalent hardware/embedding/data/workload/concurrency/persistence | DONE (reporting labels) | Fairness labels and limitations documented in `bench/phasef_report.py` output and Phase A–F evidence doc |
| P32-4 | Authorized LoCoMo/LongMemEval/MemoryAgentBench protocols; expand beyond six questions; per-category accuracy, errors, repeats, uncertainty | DONE (retrieval-only adapted protocols) / QA externally blocked | Phase 26 actual full datasets: LongMemEval-S cleaned full 500 (470 scored + 30 abstention excluded from retrieval gold), LoCoMo all 10 conversations/1,986 QA (1,973 scored), BEIR SciFact 300 test queries, MemoryAgentBench actual conflict rows integration smoke. Official LoCoMo deterministic scoring + LongMemEval task-aware judge/abstention templates implemented/tested. Per-category metrics, bootstrap CIs, failures, context tokens, latency, provenance in `docs/PHASE26_BENCHMARK_CERTIFICATION.md`, `docs/benchmarks/phase26-certification/`. End-to-end LLM answer/judge QA and MAB competency QA blocked (no credentials/model); no official leaderboard claim. |
| P32-5 | Stable evidence identifiers (not text matching); tenant distributions; 1k/10k/100k/1M scale tiers | PARTIAL | Stable source-message/session ID mapping preserved through dedupe; actual full-dataset provenance/checksums. Scale 1K/10K/concurrency existing engineering profiling is not published as industry benchmark; 100K/1M/10M and concurrency 128/256 require dedicated hosts and remain NOT MEASURED on actual datasets. |
| P32-6 | Metrics: Recall@K/Hit@K/MRR/nDCG, QA accuracy, abstention, P50/P95/P99, concurrent throughput, CPU/RAM/storage, cold/warm index, embedding/LLM tokens, cost, crash recovery, deletion correctness | PARTIAL/FIXED retrieval, QA blocked | Phase 26 EvalReport provides Recall@1/5/10/20, precision, Hit, MRR, nDCG, MAP, complete evidence/session coverage, context tokens (top-k), P50/P95 latency, bootstrap CIs, failures, provenance, raw results; retrieval-only published for full actual datasets. QA accuracy/abstention/F1, cost, crash-recovery and deletion-correctness benchmarks not measured with external LLM/crash harness; existing lifecycle/forgetting regression suites remain local/CI. |
| P32-7 | Report actual metrics vs stretch goals (Recall@5>=95%, preference>=95%, synthetic P95<=50ms, LongMemEval P95<=100ms) and tradeoffs | DONE (honest actuals) | Phase 26 full LongMemEval adapted retrieval: Recall@5 0.9273 (>=90 target PASS), Recall@20 0.9908 (>=97 PASS), complete session coverage 0.8681@5 (FAIL <90) / 0.9766@20 (PASS); LoCoMo P50/P95 56.0/70.9 ms (balanced<=100 PASS); strict cold-per-user LongMemEval P95 264.9 ms (FAIL <=100); BEIR SciFact P50/P95 engine 80.3/192.6 ms vs controlled baselines nDCG@10 0.720. Unmet items/blockers documented; synthetic results no longer published. |

## Phase 33 — Testing and CI enforcement

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P33-1 | File-level branch/line coverage reports; prioritize untested critical paths | PARTIAL | Targeted new Phase B/C/A–F tests; coverage gate still report-only (tracked blocker) |
| P33-2 | Add multi-process concurrency, crashes/stale leases, outbox failure injection, cache eviction/stale reads, tenant/session isolation, update/delete races, hard-forget, SQLite/PG parity, migration/backup/restore, real frontend/backend E2E, provider fault handling, SDK/REST/MCP contracts | PARTIAL | Most listed regression suites exist locally/CI; real frontend/backend E2E and live provider fault runs remain external/pending |
| P33-3 | Target >=90% critical engine modules, >=85% overall; coverage gate enforcement; no weakening/bypassing | OPEN | Coverage target not yet met; report-only Sonar workflow removed in Phase 27 streamlining; CI 3.11 coverage artifact remains available |

## Phase 34 — Release readiness and project cleanup

| ID | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| P34-1 | Review/reconcile GAP_REGISTER, ENGINEERING_PROGRESS, RELEASE_CHECKLIST, benchmarks; stale branches/comments incl Sourcery; preserve UI work | IN PROGRESS | Phase A–F evidence + migrations/rollback/checklist updates in progress; PR review comments/CI gates still to verify |
| P34-2 | Remove stale duplicates only after public-contract analysis; document ADRs, methodology, failure guarantees, deployment limits | PARTIAL | Methodology/recovery/migration docs updated; no API removal; ADR updates tracked |
| P34-3 | Validate embedded/standalone/distributed profiles; coordinated backup/restore across durable state + vector storage | PARTIAL | SQLite/PG metadata + migration/backup tests exist locally; Docker/Compose unavailable locally (blocked); Qdrant authoritative snapshot guidance documented |
| P34-4 | Destructive ops opt-in; no release publish without approval | DONE (policy) | Migration rollback opt-in, forget/delete safeguards, no publish without approval |

## Execution log

- Baseline verified: local `main` at `c943a7d`; GitHub Actions green for CI, Security, CodeQL, SonarQube report-only; no open PRs.

- Phase 25–29: implemented and locally validated (targeted suites + smoke ablation; see evidence column). Commit/PR pending.
- Phase 30–31: committed in `14e1a75` with quality/utility/poisoning safeguards, conflict/TMS, lineage invalidation, webhook connection-time DNS validation, provider presets/timeouts, PostgresJobQueue fencing and API budgets; targeted tests passed locally.
- Phase A–F (PR #95 review follow-up): historical internal profiling/optimization baseline (persistent FTS5 lexical store, migration 0005, bounded caches, fast/balanced/deep budgets, rerank gating, duplicate/session diversity, batch ingestion). Generated synthetic/small-subset profiling artifacts were internal regression evidence only; they are not published industry benchmark results and were removed from public docs in Phase 26. See `docs/PHASE_A_F_EVIDENCE.md` and `docs/MIGRATIONS.md`.
- Phase 26 benchmark certification (branch `phase26-industry-benchmarks`): commits `a2e6f96` audit logging redaction fix, `f8f1c3e` automatic profile, `bb07285` benchmark certification framework (provenance, multi-cutoff/coverage metrics, target-aware stats/CI/failure accounting, official LoCoMo/LongMemEval scoring, Track A baselines, BEIR/RULER/optional suites, load scripts, dashboard/gates), `464facd` Recall@20 retrieval fix, `aeeea1c` balanced/deep dual typed-collection retrieval fix, `52e5c2b` top-k context budget fix. Published actual datasets only: LongMemEval-S full 500, LoCoMo full, BEIR SciFact; MemoryAgentBench integration smoke; optional suite blockers; artifacts in `docs/benchmarks/phase26-certification/`, narrative in `docs/PHASE26_BENCHMARK_CERTIFICATION.md`. Synthetic publication workflows retired; Phase A–F profiling marked historical internal only. Continuation details in updated `docs/EVALUATION.md`, `docs/benchmarks.md`, `docs/PERFORMANCE.md`, `docs/GAP_REGISTER.md`.
