# Changelog

All notable user-facing changes to HippocampAI. Dates use UTC. Historical
implementation logs are preserved in the
[engineering history archive](docs/ENGINEERING_HISTORY.md) and are not current
release notes.

## 0.6.1 — 2026-12-29

### Added
- **Durable consistency and recovery:** independent deletion ledger in a
  control store (`CONTROL_DB_PATH` / PostgreSQL control schema), backup bundle
  ledger checksums, restore replay/scrub preventing deleted-memory
  resurrection, exclusive backup/restore write barriers, and bounded-memory
  streaming Qdrant state verification.
- **Cache and context correctness:** durable cache generations across workers,
  content-version validation rejecting stale out-of-band text edits, and hard
  formatted-output token budgets across SDK, REST (HTTP 400) and MCP.
- **Performance options:** exact batched parallel token accounting with
  overlapped ingestion accounting, ingestion fast paths, write-lock schema/version
  caching, query-time read-connection reuse, and opt-in
  `RERANK_FAST_MAX_LENGTH` (default unset; ceiling-64 measured a quality
  regression and is not enabled as default).
- **Benchmark publication:** manifest-driven deterministic charts, CSV data and
  Markdown tables covering retrieval quality, latency percentiles, ingestion,
  evidence quality, recall/latency trade-offs, load tiers and standalone
  performance follow-ups, with light/dark accessible SVG variants, provenance
  validation and stale-output CI checks.
- **Public documentation:** restructured task-oriented documentation index,
  accessible brand banner and architecture overview, real React dashboard
  screenshots captured from disposable local demo data, and an engineering
  history archive with compatibility redirects.

### Improved
- Async SQLite metadata pool uses autocommit mode with explicit transaction
  control, fixing lock contention/deadlocks observed under concurrent mixed
  authenticated load.
- Retrieval and ingestion paths (exact token counting, semantic categorizer
  fast path, prompt-injection literal prefilter, Qdrant write-lock reuse) reduce
  local latency and ingestion cost without benchmark-specific shortcuts.
- Tiered-storage demotion ordering compares explicit lifecycle levels so
  COLD/FROZEN demotions are classified correctly; demotion remains
  metadata-only to avoid irreversible text loss while restore is unavailable.

### Fixed
- Removed local absolute paths, short-lived workstream branch names and numbered internal
  phase terminology from public documentation, chart labels, generated tables
  and benchmark assets; archived historical reports remain behind
  `docs/ENGINEERING_HISTORY.md`.
- Corrected deployment documentation to describe `compose.core.yml` accurately
  as the isolated distributed PostgreSQL + Redis staging stack, with SQLite
  standalone API documented separately.
- Corrected generated benchmark metadata and standalone performance provenance:
  clean run artifacts (`db2cfe0`, `76e4c1cb`, `533b8ac`) are authoritative and
  published separately from the primary `08cf295` comparison.

### Known limitations
- Published full-dataset metrics are retrieval-only adapted-protocol results;
  official QA answer/judge accuracy is **blocked** and not claimed.
- Unmet retrieval-quality/engineering targets and every FAIL gate outcome remain
  published verbatim; no threshold was weakened.
- LongMemEval-M, competitor engine runs, sparse/late-interaction model
  evaluations, official BEIR/MTEB/VectorDBBench/ANN/SWE leaderboard submissions
  and 1M/10M infrastructure tiers remain **blocked/unavailable**; 1K/10K and a
  synthetic 100K read-scale load tier are published separately with caveats.
- Combined meaningful coverage >=85% remains unmet (documented in historical
  engineering evidence; current CI enforces active tests/gates).

## 0.6.0 — 2026-08-06

### Added
- Production hardening across authentication/tenant scoping, rate limits,
  secret redaction, request-ID logging, API error envelopes and pagination.
- MCP remote transports with bearer-token auth and read-only/allowed-tool
  scopes; provider presets, streaming and fallback chains; circuit breakers.
- Durable mutation outbox/idempotency/versions, tombstoned retention and
  forgetting, bi-temporal facts, sessions, collaboration, prospective/procedural
  memory, lifecycle consolidation and background job leasing/dead-letter tools.
- SQLite/local standalone deployment profile, PostgreSQL/Redis distributed
  profile, metadata migrations, backup/restore validation, React operations
  dashboard, Prometheus/OTLP observability and benchmark harness with gate
  status reporting.

## Earlier development

- Initial memory engine with hybrid retrieval (Qdrant vectors + BM25 + RRF +
  cross-encoder reranking), typed memory, knowledge graph, sessions,
  bi-temporal facts, consolidation/sleep-phase pipelines, MCP stdio server,
  FastAPI REST API and React frontend.
