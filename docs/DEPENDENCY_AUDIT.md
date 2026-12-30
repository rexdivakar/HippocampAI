# Dependency Audit and Hygiene

HippocampAI keeps the runtime core small and makes optional platform,
framework and provider dependencies explicit via extras. This page summarizes
current dependency hygiene and how CI verifies it; earlier audit snapshots are
preserved in the [engineering history archive](ENGINEERING_HISTORY.md).

## Runtime dependencies

`pyproject.toml` declares the core runtime requirements only (Pydantic,
pydantic-settings, httpx, cachetools, qdrant-client, rank-bm25,
sentence-transformers, transformers, tenacity, python-json-logger, PyYAML,
numpy and networkx). The core package installs and operates with Qdrant plus a
local embedding model; no API server, Redis, PostgreSQL or LLM provider is
required for embedded SDK use.

Optional extras isolate heavier surfaces:

| Extra / surface | Contents | Needed for |
| --- | --- | --- |
| `saas` | FastAPI, Uvicorn, Socket.IO, auth, PostgreSQL/Redis/Celery, SQLAlchemy/Alembic, DuckDB | REST API server, auth, jobs and distributed platform |
| Provider extras (`openai`, `anthropic`, `groq`, etc.) | Provider SDKs | Hosted LLM calls; local Ollama uses HTTP directly |
| `mcp` | MCP SDK | MCP server transport |
| `postgres`, `rq`, `parquet`, integrations | Optional storage/worker/serialization/framework adapters | Only when those surfaces are used |
| `dev` / `all` | Test, lint, type and optional stacks | Development and full feature installs |

## Verification in CI

- `scripts/validate_extras.py` checks extras consistency and packaging metadata.
- The `build` job builds wheel/sdist, runs `twine check`, installs the wheel in
  a clean virtual environment, runs `pip check` and smoke-imports the public API.
- The `security` workflow runs blocking `pip-audit` against the locked runtime
  environment with a narrowly documented ignore list, plus Trivy filesystem/
  misconfiguration scans, SBOM generation on main and workflow hygiene checks
  (`actionlint`, `Zizmor`, Gitleaks).
- Frontend dependency health is enforced by `npm audit --audit-level=high` in CI.
- Direct imports are expected to be declared or documented optional dependencies;
  lazily imported integration/framework packages must fail with an actionable
  install message.

## Operator guidance

- Install `hippocampai[saas]` only where the API/auth/jobs stack is needed; keep
  embedded SDK deployments on the core install.
- Keep optional provider credentials environment-only; never commit `.env` or
  secrets.
- Revalidate embedding dimension/model compatibility before changing embedding
  packages or models, and rerun the dependency/security/benchmark gates for
  major upgrades.
- Track documented unfixed advisories in `.pip-audit-ignore` / `.trivyignore`
  with expiry/review; do not claim zero risk or silently loosen gates.
