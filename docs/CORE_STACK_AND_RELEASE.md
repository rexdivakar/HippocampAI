# Core stack and release gates

The memory engine remains Python-first. Qdrant remains authoritative for
searchable memories and vectors. SQLite is the default standalone metadata
backend for accounts, audit, tenant data and durable maintenance jobs; PostgreSQL
is the optional distributed metadata backend and Redis is an optional cache /
coordination / broker service. PostgreSQL is not the authoritative memory store.
Do not introduce another vector or graph database just for a benchmark. A future
ontology layer should be a separate extension with stable entity and relationship
identifiers. See `docs/PHASE4_DEPLOYMENT_PACKAGING.md` for the
`embedded`/`standalone`/`distributed` profiles and `docs/GAP_REGISTER.md` for
remaining production gaps.

## Target architecture

```mermaid
flowchart LR
    APP["Clients: Python SDK, REST, local MCP"] --> ENGINE["Memory engine"]
    ENGINE --> QD["Qdrant: vectors and memory payloads"]
    ENGINE --> REDIS["Redis: cache and coordination"]
    ENGINE --> PG["PostgreSQL: accounts and relational metadata"]
    ENGINE --> MODEL["Optional model endpoint"]
    ENGINE -. future extension .-> ONT["Ontology layer (not implemented)"]
```

The diagram describes the logical service boundary, not an assertion that
every client path has identical authorization or persistence today.

## Private staging (new volumes only)

The opt-in `compose.core.yml` starts the API, PostgreSQL, Qdrant and Redis.
It defaults to project `hippocampai-core-staging`, host port 18000 and distinct
`core_*` volume keys. Do not override the project name with that of another
installation. The readiness probe checks the API, Qdrant, Redis and PostgreSQL;
this does not replace the API's simple process-liveness endpoint.
It does not publish database ports, uses a loopback API bind, and disables
automatic deduplication, consolidation and scheduling. It is a **single-trusted-user
staging stack**, not a public authenticated SaaS deployment. It does not migrate
existing volumes or manage the operator's external database infrastructure.

Export fresh random credentials in a trusted terminal; do not commit them.

```bash
export CORE_POSTGRES_PASSWORD="$(openssl rand -hex 32)"
export CORE_QDRANT_KEY="$(openssl rand -hex 32)"
export CORE_API_PORT=18000
docker compose -p hippocampai-core-staging -f compose.core.yml config --quiet
docker compose -p hippocampai-core-staging -f compose.core.yml up --build --wait
docker compose -p hippocampai-core-staging -f compose.core.yml ps
```

Persist credentials securely for later starts. Keep the new project and data
volumes separate from existing installations. Never run `down --volumes` against
production. The CI stack uses only its own disposable volumes.

The staging stack uses the Qdrant version used by CI (1.20.4). The existing full
Compose deployment is unchanged; do not upgrade a live Qdrant instance in place
from this document. Test backup/restore and follow the
supported upgrade path on a staging copy first. The distributed write lock needs
at least Qdrant 1.16. Existing external Qdrant deployments are unchanged by the
new staging file.

## Provider configuration

PR #54 proposes a shared SDK and classifier provider factory. After that PR is
validated and merged, SDK and classifier selection use the same factory. The existing Ollama,
OpenAI, Groq, and Anthropic adapters are retained. `LLM_PROVIDER=none` selects a
no-LLM engine; `ALLOW_CLOUD=false` blocks hosted adapters, but configured Ollama
can still be reached over the network. For this isolated stack the default
Ollama URL is `http://host.docker.internal:11434`; configure `LLM_BASE_URL` to
an explicitly reachable endpoint when Ollama runs elsewhere. A host Ollama
service must listen on an interface reachable by the container. For a custom
Chat Completions endpoint:

```bash
export LLM_PROVIDER=openai-compatible
export LLM_MODEL=your-served-model
export OPENAI_COMPATIBLE_BASE_URL=https://your-inference-endpoint.example/v1
export ALLOW_CLOUD=true
# Set OPENAI_COMPATIBLE_API_KEY separately using the endpoint's own key.
```

The new provider does not reuse the OpenAI key. Model selection is operator
configuration, not supplied by untrusted requests. The Chat Completions
contract is not the same as Responses API, Azure-specific authentication,
streaming tool calls, or arbitrary proprietary protocols. Validate each
model/server pair. Embedding model changes require separate re-embedding and
dimension checks; do not mix incompatible vectors in a collection.

## Benchmarks and performance

The existing README reads measured graphs and JSON from benchmark-results and
comparison-results. Keep both publisher branches. PR #53 extends comparison smoke coverage to engine changes. Run the main research profile after merging and
record the tested commit, run IDs, backend versions, corpus and configuration.
Keep honest results even when another framework is faster. Do not equate
evidence recall with answer accuracy or compare a volatile in-memory store as if
it had the same durability as a remote vector store.

```bash
gh workflow run memory-comparison.yml --repo rexdivakar/HippocampAI --ref main -f profile=research
gh workflow run qdrant-cloud.yml --repo rexdivakar/HippocampAI --ref main -f task=benchmark
```

The native Rust RRF experiment is already separate from the SDK. Adopt a native
implementation only when exact parity, packaging on supported platforms and
an end-to-end improvement have been demonstrated. The proposed #54 fixes instead
batch payload hydration, eliminate nonmatching keyword hits, remove an unused
RRF set and repair cache invalidation. Phase 20 replaces the single-active-owner 10,000-point truncation with a
bounded per-tenant BM25 LRU cache, paginated `scroll_all` rebuilds, monotonic
Redis write versions, bounded reranking and independent graph-hit hydration;
`bench/scalable_retrieval.py` provides configurable multi-tenant scale tiers.

## Release gates

1. Review PR #53, #54, #55 and the staging stack independently. Resolve UI and database
   branch conflicts without overwriting current authentication, MCP, or memory
   retention features. Review Dependabot #39 package-by-package.
2. Require passing CI across Python 3.11–3.12, frontend Docker build, security,
   SonarQube, core stack integration and all comparison adapters. Warnings
   retained by existing lint/type baselines must be reviewed, not ignored as
   evidence of correctness.
3. Run main research and synthetic performance workflows and verify both report
   publishers completed for the exact candidate commit. Review per-category
   recall, p95/p99, operation counts and errors. Add comparable repeated runs
   and durability-equivalent backends before any superiority claim.
4. Before public SaaS: fail closed on auth startup, bind verified tenant identity
   to every operation (including ID-based reads, writes, exports and Socket.IO),
   validate request limits and secrets, test cross-tenant authorization and
   backup/restore, review task races, and validate upgrades on staging.
5. After acceptance, create a separate version/changelog PR from current main.
   Update package metadata and public version strings consistently, regenerate
   the lock, validate distributions and run TestPyPI with an rc tag. Verify the
   installed wheel from TestPyPI. Only publish the stable tag via the existing
   PyPI trusted-publishing workflow after review, and verify PyPI availability.
6. Announce the released version on LinkedIn only after publication, with links
   to the changelog, PyPI, methodology, real graphs and tested limitations.
