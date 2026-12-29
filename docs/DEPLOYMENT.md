# Deployment Guide

HippocampAI supports four deployment profiles (`DEPLOYMENT_PROFILE=auto` infers
`standalone` for SQLite or `distributed` for PostgreSQL). Validate a configuration
with `python -m hippocampai.deployment --json profile`.

## 1. Embedded (SDK/library)

```bash
pip install hippocampai
docker run -d --name hippocampai-qdrant \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  qdrant/qdrant:v1.20.4@sha256:82ffd84c4e2fff9634e7d2ef1e48c17f397585e0f96e6d90362b95c89d8e6439
```

Required: Python 3.11+, Qdrant server (pinned digest above tested locally and in
CI). Optional: Redis, PostgreSQL, Ollama/cloud LLM. Default metadata/local cache
use SQLite and in-process storage. Bind development containers to localhost.
`LLM_PROVIDER=none` disables LLM calls; first-run embedding/reranker model
downloads are described in [QUICKSTART.md](QUICKSTART.md). Configuration
variables are listed in the generated [CONFIGURATION.md](CONFIGURATION.md).

## 2. Standalone API (single node)

```bash
pip install "hippocampai[saas]"
export DEPLOYMENT_PROFILE=standalone DB_TYPE=sqlite CACHE_BACKEND=local
export SQLITE_PATH="$PWD/data/hippocampai_auth.db"
export JOBS_SQLITE_PATH="$PWD/data/hippocampai_jobs.db"
export QDRANT_URL=http://localhost:6333 USER_AUTH_ENABLED=false
uvicorn hippocampai.api.async_app:app --host 127.0.0.1 --port 8000 --workers 1
```

SQLite metadata, local cache and SQLite durable jobs require a single API worker.
Authentication/rate limiting use SQLite and process-local rate limiting in this
profile; set strong credentials and a TLS reverse proxy before exposing the API.
Background jobs have leases/fencing/dead-letter support and can be inspected via
admin routes. See [SAAS_API_COMPLETE_REFERENCE.md](SAAS_API_COMPLETE_REFERENCE.md).

## 3. Isolated core Compose stack

`compose.core.yml` is the maintained isolated **distributed** staging stack
(PostgreSQL + Redis + Qdrant + API), **not SQLite standalone**:
`DEPLOYMENT_PROFILE=distributed`, `DB_TYPE=postgres`, `CACHE_BACKEND=redis`,
`JOBS_BACKEND=sqlite` with a single API worker, `USER_AUTH_ENABLED=false`, admin
routes disabled, LLM disabled by default (`LLM_PROVIDER=none`), and required
secrets with no deployable defaults. Use the standalone SQLite profile in
Section 2 for a single-node API without PostgreSQL/Redis:

```bash
cp .env.example .env   # set CORE_QDRANT_KEY, CORE_REDIS_PASSWORD, CORE_POSTGRES_PASSWORD
docker compose -f compose.core.yml up --build -d
curl http://127.0.0.1:18000/healthz
```

The stack runs `hippocampai-metadata migrate` before starting the API with one
worker, uses health checks, and stores data in named volumes. PostgreSQL and
Redis are required for this profile; removing them fails readiness as tested in
CI. Stop and remove
volumes with `docker compose -f compose.core.yml down --volumes` for disposable
environments. Tear down/cleanup secrets before sharing a host.

## 4. Full self-hosted platform (`docker-compose.yml`)

`docker-compose.yml` adds the React frontend bundle, Celery worker/beat, Flower,
Prometheus and Grafana to the API/Qdrant/Redis/PostgreSQL services:

```bash
cp .env.example .env   # set all required Compose secrets (no deployable defaults)
docker compose up -d
```

Ports are bound to `127.0.0.1` by default. Before production use:

1. Set `USER_AUTH_ENABLED=true` for shared deployments (or keep the stack on a
   trusted single-user host with `USER_AUTH_ENABLED=false` and loopback-only ports).
2. Provide unique secrets (PostgreSQL, Redis, Qdrant, Flower, Grafana) via a
   secrets manager; never commit `.env`.
3. Terminate TLS with a reverse proxy and place the API behind proxy auth/rate
   limiting; distribute multiple Uvicorn workers only with distributed metadata
   and Redis/Celery or an external scheduler.
4. Monitor Celery workers and API health; enable durable job health checks from
   the admin endpoints and alerting from Prometheus/OTLP metrics.
5. Review `docs/PRODUCTION_BASELINE.md`, [SECURITY.md](SECURITY.md),
   [BACKUP_RECOVERY.md](BACKUP_RECOVERY.md) and
   [MONITORING_INTEGRATION_GUIDE.md](MONITORING_INTEGRATION_GUIDE.md).

**Current limitations:** the legacy empty `admin_ui/` nginx placeholder was
removed from Compose; use the `frontend/` React application (port 81 in Compose
or `npm run dev`), which includes the operations, lifecycle and observability
admin pages. Celery worker and beat now expose Compose healthchecks; durable
job workers periodically recover expired leases from crashed peers, fence
stale completions and enforce a bounded pending queue (`JOBS_MAX_PENDING`).
SQLite jobs remain single-owner in the distributed profile; use `JOBS_BACKEND=postgres`
or Celery for multi-process workers. Hosted provider calls, external LLM judge
benchmarks and live OTLP/Langfuse delivery require operator
credentials/endpoints and are not claimed by local validation. See
[Benchmarks](benchmarks.md) for current measured evidence and documented
limitations.

## 5. Distributed / multi-worker

```env
DEPLOYMENT_PROFILE=distributed
DB_TYPE=postgres
CACHE_BACKEND=redis
JOBS_BACKEND=postgres   # or external Celery/RQ; SQLite jobs require one worker
POSTGRES_HOST=postgres
REDIS_URL=redis://:password@redis:6379/0
```

`hippocampai-metadata` manages versioned SQLite/PostgreSQL metadata migrations,
backup/restore and portable migration to SQLite; see
[MIGRATIONS.md](MIGRATIONS.md) and [BACKUP_RECOVERY.md](BACKUP_RECOVERY.md).
Qdrant snapshots are whole-collection backups and are not tenant-scoped; scrub
exported artifacts when hard-forgetting memories (`MemoryExporter.forget_from_export`,
snapshot purge routes).

## 6. Frontend

```bash
cd frontend
npm install
npm run dev    # Vite dev server (port 5173) targeting local API proxy
npm run build  # production bundle served by frontend/Dockerfile
```

The frontend includes login, memory management, observability, lifecycle,
operations and graph pages. Auth/API base URLs are configured via
`VITE_API_URL` / proxy settings in `frontend/vite.config.*` and nginx config.

## Compatibility and verification

- CI validates `compose.core.yml` with Docker Compose and probes real HTTP
  remember/recall/tenant isolation plus Redis outage readiness; local Docker-less
  validation can only validate YAML/config and metadata/profile behavior.
- Container image and filesystem security scans run in the Security workflow
  (Trivy) and require Docker/CI for live validation.
- Runtime support: Python 3.11+; Qdrant 1.20.4 tested locally; PostgreSQL 15+ /
  Redis 7.2+ in Compose. See [CORE_STACK_AND_RELEASE.md](CORE_STACK_AND_RELEASE.md)
  and [CI](CI.md) for validation gates.
