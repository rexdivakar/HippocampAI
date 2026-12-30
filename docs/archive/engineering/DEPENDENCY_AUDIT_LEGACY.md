# Dependency audit (2026-12-25)

Scope: `main` code at `99d2ebc` with Phase 2 benchmark/docs changes only.
This audit covers declared dependencies, direct imports, optional-import behavior,
extras consistency, installed footprint and known-vulnerability reports. It does
not remove or rename public extras/modules without separate compatibility review.

## Method

- Environment inspected: Python 3.13.17 macOS arm64 `.venv` with dev + SaaS
  extras (183 distributions, 1,031.9 MB site-packages total).
- Static scan: AST import scan over `src/hippocampai/**/*.py`, compared with
  `pyproject.toml` dependencies and optional-dependency groups.
- Packaging checks: `.venv/bin/pip check` (no broken requirements);
  `.venv/bin/uv lock --check` (lock is consistent with `pyproject.toml`).
- Security checks: `.venv/bin/pip-audit` against the installed environment and
  against `uv export --frozen --all-extras --no-hashes --no-emit-project`
  (all extras locked set). `safety 2.3.4` was unavailable in this environment
  (`pkg_resources` import error), so results below use `pip-audit` only.
- `pip-audit` skips the local `hippocampai` project distribution because it is
  not published on PyPI; findings cover dependencies.

## Declared runtime dependencies

All 11 declared runtime requirements are imported somewhere in `src/`:

| Dependency | Import(s) observed | Notes |
| --- | --- | --- |
| `pydantic`, `pydantic-settings` | models/config across package | core |
| `python-dotenv` | `api/app.py` | also pulled by `pydantic-settings`; API uses `load_dotenv` |
| `httpx` | adapters/remote backend/triggers | Ollama adapter uses HTTPX, not the `ollama` SDK |
| `cachetools` | classifier/cache helpers | core |
| `qdrant-client` | vector/monitoring/API modules | core |
| `rank-bm25` | `retrieval/bm25.py` | core retriever |
| `sentence-transformers` | embedder/reranker | pins `transformers<5` transitively today |
| `tenacity` | `utils/retry.py` | core retry |
| `python-json-logger` (module `pythonjsonlogger`) | `utils/structured_logging.py` | core logging |
| `PyYAML` (module `yaml`) | `schema/registry.py` | core schema |

### Direct imports not declared as direct requirements

These are currently available transitively, so the current test environment
passes, but they are undeclared coupling to another package's dependency tree:

- `numpy` — imported at module level by `client.py` and 15 other files.
- `networkx` — imported by graph persistence/knowledge graph/memory graph/graph retriever.
- `starlette` — imported by API app/middleware and monitoring metrics (transitive via FastAPI).
- `kombu` — imported by `celery_app.py` (transitive via Celery).
- `rich` — imported by `cli/main.py` (transitive via `typer[all]`).
- `python-dateutil` (`dateutil`) — lazy imports in consolidation API/tasks and
  consolidation task helpers; not declared in core or `saas`.

Recommendation: declare direct top-level imports (`numpy`, `networkx`) explicitly
or constrain them in a packaging PR, and add the remaining ones to the extra that
owns them. Do not rely on transitive resolution for top-level core imports.

### Optional/guarded imports that need explicit extras or docs

| Import/module | Behavior today | Recommendation |
| --- | --- | --- |
| `croniter` in `prospective/prospective_memory.py` | Lazy import; logs warning and falls back to no custom-cron recurrence. Prospective memory is opt-in (`ENABLE_PROSPECTIVE_MEMORY=false` default). | Add a documented optional extra (or declare where prospective memory is enabled). |
| `pyarrow` in `portability/exporter.py` / `importer.py` | Lazy import with clear `pip install pyarrow` error for Parquet. | Add a `parquet` extra and document it. |
| `psycopg2` in `consolidation/db.py` | Lazy import for PostgreSQL consolidation mode; error message suggests `psycopg2-binary`. | Add a PostgreSQL extra (e.g. `psycopg2-binary`) or document the manual dependency. |
| `rq` in `saas/tasks.py` | Lazy import when backend `"rq"` selected; falls back to inline with warning. | Add `rq` to the SaaS/worker extra or document it. |
| Integration frameworks: `langchain_core`, `langchain_classic`, `llama_index`, `crewai`, `autogen`/`autogen_agentchat`, `pydantic_ai` | Lazy imports inside `hippocampai/integrations/*`; no extras are declared. | Add per-framework extras or document install commands; test import contracts independently. |
| `ollama` | Removed from `ollama`/`saas`/`all` extras and `uv.lock` in Phase 22; `src/` never imported the SDK because `provider_ollama.py` uses `httpx` directly. | No action; install Ollama server and point `LLM_BASE_URL` at it. |
| `flask`, `flask-cors`, `flower`, `alembic`, `sqlalchemy`, `email-validator` | Not imported directly in `src/`. `email-validator` is required by Pydantic `EmailStr` in `auth/models.py`; `duckdb` is lazily exported by `storage/__init__` (do not let core import trigger it). `flask`/`flower`/`alembic`/`sqlalchemy` may be deployment or legacy extras. | Keep `email-validator` with auth/SaaS; review legacy extras with consumer/docs evidence before removal. |

## Extras consistency findings

- `all` is documented as "All optional dependencies (SaaS + all LLM providers)"
  and `README.md` calls `hippocampai[all]` "Everything (SaaS + all providers)",
  but `all` omits `duckdb`, `alembic`, `sqlalchemy[asyncio]` (present in `saas`)
  and omits `mcp` (its own `mcp` extra and `dev` contain `mcp`).
- Impact: `[all]` does not provide every SaaS/storage/MCP dependency promised by
  docs; lazy imports avoid breaking core imports, but users relying on `[all]`
  can hit missing optional features. Align `all` with `saas` plus `mcp` (and
  providers) in a packaging PR, or change docs if a narrower `all` is intended.
- `[saas]` includes heavy optional storage packages (`duckdb`, `sqlalchemy`,
  `alembic`) that are not needed by core Qdrant memory operations; keep them
  optional and document profile-specific installs (see Phase 3/4 profiles).

## Installed footprint (dev + SaaS environment)

Total measured site-packages footprint: **1,031.9 MB across 183 distributions**.
Largest distributions by installed file bytes:

| Distribution | Size | Notes |
| --- | ---: | --- |
| `torch` | 500.8 MB | pulled by `sentence-transformers` (embedding/reranker runtime) |
| `scipy` | 67.2 MB | transitive of embedding stack |
| `mypy` | 58.8 MB | dev only |
| `transformers` | 50.0 MB | transitive of `sentence-transformers` |
| `duckdb` | 43.8 MB | optional SaaS storage |
| `grpcio` | 39.2 MB | Qdrant/transport stack |
| `scikit-learn` | 31.2 MB | embedding stack |
| `sympy` | 25.6 MB | transitive of torch |
| `ruff` | 21.7 MB | dev only |
| `numpy` | 19.8 MB | direct import, transitive today |
| `pillow` | 11.4 MB | transitive of transformers |

Core SDK installs will still pull the embedding stack (and therefore torch); the
largest avoidable dev/SaaS footprint is in dev tooling and optional storage
packages. This measurement is an installed environment snapshot, not wheel size.

## Known vulnerabilities (`pip-audit`)

Counts are `pip-audit` advisory records (the tool can report duplicate/aliased
records for the same underlying advisory).

### Locked all-extras set before this audit

**110 advisory records across 16 packages** in `uv.lock`:
`anyio`, `certifi`, `dnspython`, `filelock`, `fsspec`, `mkdocs-material`,
`pillow`, `pyjwt`, `pytest`, `sentence-transformers`, `setuptools`, `tornado`,
`transformers`, `urllib3`, `virtualenv`, `werkzeug`.

Most of these were transitive/dev/docs packages with fixes available within the
existing constraints.

### Lock refresh applied in Phase 2

`uv lock --upgrade` was run within the existing `pyproject.toml` constraints.
Result: locked all-extras audit reduced to **14 advisory records across 4
packages**, matching the audited installed environment:

| Package | Version | Advisory records | Fix versions reported | Constraint/blocker |
| --- | --- | ---: | --- | --- |
| `pillow` | 13.0.0 | 1 | none reported | transitive of embedding stack; no fix version published in audit data yet — monitor |
| `pytest` | 7.4.4 | 2 | 9.0.3 | `dev`/`test` pin `<8.0`; pytest 9 migration needs plugin/test validation |
| `sentence-transformers` | 2.7.0 | 1 | 5.6.0 | declared `<3.0`; comparison workflow pins 2.7.0; major upgrade needs embedding/reranker parity + benchmark revalidation |
| `transformers` | 4.57.6 | 10 | 5.x (various) | pulled by `sentence-transformers` 2.7 / pinned in comparison workflow; major upgrade requires sentence-transformers/torch compatibility and benchmark parity |

Lock refresh verification:
- `uv lock --check` passed (locked resolution: 290 packages).
- `uv sync --locked --extra dev --extra saas --python 3.13 --dry-run` succeeded.
- `.venv/bin/ruff check .` passed; 32 benchmark/baseline regression tests passed
  in the current environment.

### Recommended remediation order

1. Treat the remaining `pytest`, `sentence-transformers`, `transformers` findings
   as a dedicated compatibility/security PR: upgrade pytest and plugin/test stack
   first (low runtime risk), then evaluate `sentence-transformers` 5.6+ /
   `transformers` 5.x with embedding dimension/parity checks and rerun the smoke
   and comparison baselines. Do not silently change the pinned comparison stack.
2. Track `pillow` CVE-2026-137940 upstream and bump as soon as a fixed version
   is available.
3. Fix extras/direct-dependency gaps in the packaging PR (Phase 4): align `all`,
   add integration/optional extras, declare direct `numpy`/`networkx` imports,
   and publish minimal-vs-SaaS install profiles.
4. Add the lock audit as a scheduled/CI dependency check once major pins are
   resolved, and keep reporting advisory counts without claiming zero risk.

## Phase 20 remediation (2026-12-26)

The security review found remaining lock advisories in `sentence-transformers`,
`transformers`, `pillow`, `filelock`, `dnspython`, plus `pip`/`setuptools` in
the audit environment and Trivy's Dockerfile root-user misconfiguration.

- Python baseline raised to `>=3.11` (3.10 EOL; required for Pillow 13 wheels).
- `sentence-transformers>=5.6,<6.0` resolves **5.7.0** and a direct
  `transformers>=5.25,<6.0` resolves **5.27.1**, fixing the critical
  sentence-transformers advisory and fixed transformers HIGH advisories.
- Lock now resolves `filelock 4.7.0`, `dnspython 2.9.2`, and no longer contains
  Pillow (the 5.x sentence-transformers stack does not require it).
- Security workflow upgrades `pip` and `setuptools` in the isolated audit venv
  before running blocking `pip-audit`; only advisory IDs without a published fix
  (`CVE-2026-80047`, `PYSEC-2025-217`, `PYSEC-2026-4174`) remain in
  `.pip-audit-ignore`. `.trivyignore` contains only `CVE-2026-80047`.
- New HIGH/CRITICAL findings now fail the security workflow; Trivy checks run
  with `exit-code: 1`. The frontend Dockerfile runs as non-root `app`, resolving
  `DS-0002`.
- Comparison workflow common encoder pins were updated to the secure stack
  (sentence-transformers 5.7.0 / transformers 5.27.1 / huggingface-hub 2.8.0 /
  torch 2.16.0) to avoid conflicting with the hardened `hippocampai` core.
- Local verification: `uv lock --check` passed (234 packages), local `.venv`
  upgraded to sentence-transformers 5.7.0 / transformers 5.27.1, and Gitleaks
  passes git history with the two fake-redaction fingerprints documented.
  Trivy/pip-audit network database scans are verified in CI against live feeds.
