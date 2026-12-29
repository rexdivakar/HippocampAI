# Release Readiness Checklist

Use this checklist before tagging/publishing a HippocampAI release. Do not mark
items complete unless the referenced command/run actually produced evidence.

## 1. Source and hygiene
- [ ] `git status` clean on the release commit; no secrets in tracked files.
- [ ] `ruff check .` passes.
- [ ] `python -m pytest tests/test_public_memory_contract.py -m "not integration" -q`
      passes (public SDK contract guard).
- [ ] Frontend gates pass in `frontend/`: `npm ci`, `npm run lint`, `npm test`,
      `npm run build`, and `npm run test:e2e` (after Playwright Chromium install).
- [ ] `npm audit --audit-level=high` in `frontend/` passes with no unapproved
      high/critical advisories.
- [ ] Forgetting/retention drill verified: telemetry/provenance/bi-temporal/audit
      redaction, export redaction helper, metadata backup cleanup dry-run/apply,
      and explicit snapshot purge if snapshots exist.
- [ ] Review `docs/GAP_REGISTER.md` and update statuses/blockers honestly.

## 2. Unit/integration/security gates
- [ ] Full local unit suite with disposable local Qdrant:
      `pytest tests/ -m "not integration and not benchmark" --timeout=60 -q`.
- [ ] CI Python 3.11/3.12 matrix, integration tests, blocking lint/mypy, build
      package, security scans (Semgrep/Trivy/CodeQL), SBOM upload, and
      standalone/core-compose job are green on the release commit.
- [ ] Verify disposable test resources are cleaned: local Qdrant stopped/deleted,
      temp SQLite files removed, test Redis DBs empty, remote Qdrant/Redis untouched.

## 3. Deployment profiles and migrations
- [ ] `DEPLOYMENT_PROFILE=standalone` startup works with SQLite/local cache/jobs
      and no PostgreSQL/Redis.
- [ ] `DEPLOYMENT_PROFILE=distributed` validation works; non-default
      `POSTGRES_PASSWORD`, shared Redis, and single-owner SQLite job/Celery
      expectations documented.
- [ ] `hippocampai-metadata migrate --dry-run` / `status` verified against a copy.
- [ ] Backup/restore drill on SQLite metadata + job DB (or PostgreSQL
      `pg_dump`/`pg_restore`) with manifest/checksum verification and
      pre-restore safety copy.
- [ ] Optional PostgreSQL-to-SQLite report: `hippocampai-metadata --json
      migrate-to-sqlite --dry-run` reviewed before apply/overwrite.
- [ ] PostgreSQL migration/backup/outbox/lifecycle validation on disposable PG
      before distributed production release (blocked in environments without PG).
- [ ] Migration `0005_lexical_change_tracking` status/dry-run/apply/rollback/
      re-apply drill verified on SQLite and disposable PostgreSQL; lexical index
      recovery drill documented in `docs/MIGRATIONS.md` (never delete Qdrant or
      tenant metadata during rollback).

## 4. Configuration and security review
- [ ] No default secrets in deployed environment (`POSTGRES_PASSWORD`,
      `REDIS_PASSWORD`, `QDRANT_API_KEY`, `FLOWER_PASSWORD`,
      `GRAFANA_ADMIN_PASSWORD`, `MCP_AUTH_TOKEN` for non-loopback remote MCP,
      API keys); compose binds host ports to loopback by default.
- [ ] `LLM_PROVIDER=none` works for memory write/read without LLM.
- [ ] Cloud provider consent (`ALLOW_CLOUD`) and explicit fallback provider
      reviewed; circuit breaker settings tuned.
- [ ] Authentication/admin/tenant ownership tests pass; request body limits and
      login throttling configured.
- [ ] Admin bootstrap uses explicit `scripts/init_admin.py` with strong
      `ADMIN_PASSWORD`; no default `admin123` or hardcoded Flower password
      appears in scripts/docs; Flower credentials come from environment.
- [ ] Observability overview (`GET /api/observability/overview`) owner-scope and
      secret/path exclusion tests pass; frontend ObservabilityPage Vitest/axe
      checks pass.

## 4b. Telemetry export
- [ ] Confirm `mypy src --ignore-missing-imports`, `pip-audit`, Trivy and Gitleaks
      are blocking with only documented unfixed allowlist entries.
- [ ] If external observability is required, configure
      `OTEL_EXPORTER_OTLP_ENDPOINT`/headers or Langfuse keys and verify an explicit
      `client.export_telemetry_otlp()` / `export_telemetry_langfuse()` call.

## 5. Benchmarks and claims
- [ ] Only cite benchmarks from a pinned commit with reproducible artifacts,
      provenance, hardware, dataset licenses, and measured metrics
      (Recall@5/Hit@5/MRR/nDCG, P50/P95/P99, throughput, storage amplification).
- [ ] Run deterministic smoke baseline/eval on release candidate; do not publish
      superiority claims without matched reproducible runs.
- [ ] MemoryAgentBench local loader/export smoke and engine-adapter selection
      (`--engine`) checked when benchmark datasets are available.
- [ ] Licensed LongMemEval/LoCoMo/MemoryAgentBench runs remain scheduled/blocked
      until datasets and environment are available.
- [ ] Phase A–F evidence regenerated from measured artifacts with
      `bench/phasef_report.py`; cache-hit pass excluded from warm-unique claims;
      smoke/LongMemEval/mixed/scale/concurrency before/after rows and blocker
      labels reviewed (`docs/PHASE_A_F_EVIDENCE.md`).

## 6. Publishing (requires explicit approval)
- [ ] Build wheel/sdist and inspect metadata;
      verify install in a clean environment.
- [ ] Update CHANGELOG/release notes with verified commit/evidence.
- [ ] Tag and publish via approved production workflow (`publish-pypi.yml`)
      only after explicit maintainer approval; validate the built wheel/sdist
      artifact before publishing.
