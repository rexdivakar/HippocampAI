# Phase 69 — Production reliability, outage handling and deployment evidence

Date: 2026-12-28. Scope: fault/outage recovery, cache/backpressure behavior,
crash durability, backup/restore integrity, OTel-compatible metrics export,
deployment compatibility, and dependency/security checks.

## Implemented changes

### 1. Degraded retrieval during backend outages

`HybridRetriever.retrieve()` now isolates failures per stage:
vector search/lexical search/hydration/graph search failures are logged and the
remaining stages continue. If Qdrant search fails, FTS5/BM25 lexical fallback
still returns results; if both backends are empty/unavailable, recall returns an
empty list rather than raising on the request path. Tests:
`tests/test_phase69_reliability_operations.py::test_retriever_degrades_to_lexical_when_qdrant_search_is_unavailable`.

### 2. Redis cache outage behavior (startup and mid-flight)

- Startup with `CACHE_BACKEND=auto` falls back to `LocalMemoryKVStore`;
  `CACHE_BACKEND=redis` fails fast instead of silently downgrading.
- `MemoryManagementService` treats Redis as disposable cache in reads, writes,
  deletes, query-cache writes, and BM25 write-version bumps. If Redis becomes
  unavailable after startup, memory create/update/delete/get/recall continue
  against Qdrant + durable SQLite/PG state; a process-local monotonic BM25
  version fallback preserves same-process invalidation, and durable
  mutation-store versions converge other workers. Warnings are logged once per
  outage with exception type only (no secrets/cache values). Tests:
  `test_redis_auto_fallback_to_local_cache_and_strict_redis_error`,
  `test_async_service_continues_when_redis_outage_occurs_mid_flight`.

### 3. PostgreSQL outage behavior

`initialize_auth_runtime()` degrades when optional auth is disabled
(`USER_AUTH_ENABLED=false`): connection failure leaves auth/rate-limit state
absent and logs a warning. When authentication is required it fails closed with
`RuntimeError("Required authentication backend is unavailable")`. Deployment
profile validation rejects distributed profile mismatches (e.g. non-Postgres
DB, local cache, missing/default PostgreSQL password). Tests:
`test_auth_runtime_degrades_without_pg_or_fails_closed_when_required`,
`test_backup_restore_checksum_rejection_and_deployment_compose_compatibility`,
plus existing `tests/test_deployment_metadata.py`.

### 4. Bounded queues and backpressure

- `_SpanSyncScheduler`: bounded priority queue (`max_queue`), per-scope
  coalescing, drops lower-priority/new scopes when full, coalesces in-flight
  scopes. Test:
  `test_span_sync_scheduler_queue_is_bounded_with_priority_backpressure`.
- Durable `SQLiteJobQueue`: lease-based claim, stale-worker recovery, fencing
  tokens, exponential retry backoff, exhausted-state dead letter, dead-letter
  requeue/reset, and bounded claim/listing. Test:
  `test_job_queue_crash_recovery_backoff_fencing_and_dead_letter`.
- `MemoryManagementService._ingestion_semaphore` bounds concurrent ingestion
  (`max_concurrent_ingestions`, default 64) around Qdrant writes.

### 5. Crash/restart durability and backup/restore integrity

- SQLite `MutationStore`: completed operation, idempotency key, entity version,
  pending intent, and tombstone survive reopening the DB. Replaying the same
  idempotency key returns the stored completed result and re-completing does not
  advance the generation. Test:
  `test_sqlite_mutation_store_restart_durability_and_idempotent_replay`.
- Metadata online backup writes a SHA-256 manifest; restoring a corrupted backup
  is rejected before touching the live DB; the live DB passes SQLite
  `PRAGMA integrity_check`. Test:
  `test_backup_restore_checksum_rejection_and_deployment_compose_compatibility`;
  broader migration/adoption/rollback coverage remains in
  `tests/test_deployment_metadata.py` (16 passed).

### 6. OTel-compatible metrics export

Added Prometheus → OTLP/HTTP JSON metrics conversion and export:

- `hippocampai.telemetry_export.prometheus_text_to_otlp_metrics()` converts
  Prometheus text to OTLP `resourceMetrics`/`scopeMetrics`/`metrics` for
  counters (monotonic sum), gauges/info, and histograms (bucket counts/explicit
  bounds, cumulative→delta conversion, `_sum`/`_count`).
- `prometheus_client.parser` is used when installed; a bounded dependency-free
  parser handles counters/gauges/histograms from `# TYPE` lines otherwise.
- Sparse/zero series and failure/error labels are preserved; `NaN`/`±Inf`
  values and malformed lines are skipped (never exported or fabricated).
- Metric names/units are preserved (`_seconds`→`s`, `_bytes`→`By`,
  `_milliseconds`→`ms`).
- Secret redaction (`hippocampai.utils.redaction.redact_value`) is applied to
  metric labels, resource attributes, and span attributes. Transport auth
  headers for the collector remain intentional and are not included in
  payloads.
- `normalize_otlp_metrics_endpoint()` accepts base OTLP URLs, `/v1`,
  `/v1/traces`, and `/v1/metrics`; `export_metrics_otlp()` uses
  `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`/`OTEL_EXPORTER_OTLP_METRICS_HEADERS`
  with fallback to generic `OTEL_EXPORTER_OTLP_*`.
- `MemoryClient.export_metrics_otlp()` exports the live Prometheus registry
  explicitly (no background export).

Tests:
`test_otlp_metrics_payload_conversion_and_exporter`,
`test_otlp_metrics_preserve_zero_failure_labels_reject_non_finite_and_redact_secrets`,
`test_otlp_metrics_dependency_free_parser_fallback`,
`test_client_export_metrics_otlp_uses_live_registry`.

OTLP payload shape and HTTP POST behavior are verified with a fake transport;
no live OTLP collector is configured locally. External collector validation is
documented as a follow-up (start any OTLP/HTTP collector on `:4318`, set
`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=http://127.0.0.1:4318`, then run
`client.export_metrics_otlp()`).

### 7. Deployment/security/dependency checks

Local commands run on the branch working tree:

| Check | Command | Result |
| --- | --- | --- |
| Tests | `.venv/bin/python -m pytest tests/test_phase69_reliability_operations.py -q` | 13 passed |
| Targeted regression | `pytest tests/test_phase69... tests/test_phase20... tests/test_phase47... tests/test_phase65... tests/test_deployment_metadata.py tests/test_phase38... -q` | 62 passed |
| Workflow lint | `actionlint -color` | clean (exit 0) |
| Workflow security audit | `.venv/bin/zizmor --offline .github/workflows` | no findings (2 ignored, 47 suppressed) |
| Secret history scan | `gitleaks git --redact --gitleaks-ignore-path .gitleaksignore .` | no leaks found in full local history (~64 MB) |
| Dependency audit (clean runtime env) | `uv sync --frozen --no-dev --extra api --extra saas` then `python -m pip_audit --path <env>/lib/python3.13/site-packages --format json $(grep -v '^#' .pip-audit-ignore \| sed 's/^/--ignore-vuln /')` | 122 dependencies, **0 unallowlisted vulnerabilities** (`No known vulnerabilities found`) |
| Lock check | `uv lock --check` | consistent (233 packages resolved) |

Notes and blockers:

- Local developer `.venv` audit reports 3 advisories in 2 packages: `pytest`
  7.4.4 (`PYSEC-2026-1845`, fix 9.0.3; dev/test-only pin `<8.0`) and `pillow`
  13.0.0 (`CVE-2026-137940`, no fix; not required by runtime `.[api,saas]`
  metadata). The clean locked runtime environment audit above is the relevant
  CI-equivalent result.
- `docker`/`go`/`trivy` binaries are unavailable on this machine, so the
  Compose core runtime, container image build/scan, and GitHub Actions
  `core-compose`/`trivy` workflows were not executed locally. Workflow YAML is
  validated with `actionlint`/`zizmor`; live PostgreSQL/Redis/Qdrant fault tests
  use deterministic fake/stub backends in unit tests, with real-service Compose
  outage coverage delegated to `.github/workflows/core-compose.yml`.
- Remote CI checks (security workflow, Sonar/CodeQL, branch protection) require
  push/credentials and remain to be confirmed on the PR.

## Reproduce

```bash
.venv/bin/python -m pytest tests/test_phase69_reliability_operations.py -q
gitleaks git --redact --gitleaks-ignore-path .gitleaksignore .
actionlint -color
.venv/bin/zizmor --offline .github/workflows
uv lock --check
```
