# Production memory-engine baseline

HippocampAI is a memory engine. Ontology and domain-specific semantic reasoning
are future extensions, not new required services.

## Compatibility scope and evidence

This table specifies the intended compatibility contract, **not verified support
for every vendor**. Confirm each implementation with automated tests before
advertising it as supported. Adapters must remain optional and use a common
memory/embedding/generation contract with independently configurable endpoint,
model, credentials, timeout, and dimensions. Unsupported capabilities must fail
clearly rather than silently switch providers or change stored memory identities.

| Layer | Requested baseline | Evidence required |
|---|---|---|
| Python SDK | Synchronous and asynchronous remember/recall/list/delete | Import, signature, lifecycle and concurrent-operation tests |
| HTTP API | REST with OpenAPI, versioned schemas, auth and tenant scopes | Schema, auth, errors, pagination, timeout and isolation tests |
| MCP | Local stdio; authenticated remote transport only once implemented and tested | Protocol negotiation, tool schemas, cancellation, scopes and isolation |
| Local embedding | Sentence-transformers/Hugging Face | Reproducible vectors, dimension checks, batching, CPU fallback |
| Hosted embedding | OpenAI-compatible embeddings; native adapters only where verified | Mock endpoint contracts, invalid responses, dimensions and retries |
| Local generation | Ollama, vLLM, SGLang or other compatible endpoint where verified | Configurable base URL, tool-call/JSON capability and timeout handling |
| Hosted generation | OpenAI, Azure OpenAI, Anthropic, Gemini and compatible gateways where verified | Separate protocol adapters for differing native APIs; mocked contracts and optional live checks |
| Agent frameworks | LangChain/LangGraph, LlamaIndex, AutoGen, CrewAI, PydanticAI where adapters exist | Version-pinned import and behavior tests; no required framework in core |
| Observability | Structured log context, metrics, optional OpenTelemetry | Sensitive-data redaction, trace propagation and disabled telemetry behavior |

Memory operations must function with generation disabled. An embedding provider
change must not silently mix vector dimensions or incompatible embeddings in
existing collections. Do not allow server-side arbitrary public endpoint
selection or tenant-provided credentials to escape the tenant/security boundary.
Separate credentials from model config and never run paid provider calls on
untrusted feature PRs. Test provider errors with local disposable fake servers;
put optional real-provider tests behind environment approvals and restricted credentials.

## Production acceptance

- Preserve exact memory identity, distinct facts, deletion/tombstone behavior,
  temporal history, tenant isolation and explicit consolidation.
- Keep one relational metadata backend for hosted durable transactions: Qdrant
  stays authoritative for memory records/vectors/payloads, while hosted
  deployments use PostgreSQL and standalone/local deployments use SQLite for
  auth/accounts/audit/tenant/job metadata. Redis cache/broker and Celery/RQ
  workers are optional distributed extensions; local cache and SQLite durable
  jobs cover single-process profiles. Avoid new databases until justified by a
  measured requirement.
- Verify cold startup, shutdown, crash recovery, database and cache outages,
  queue retry/idempotency, concurrent writers, token scopes, credentials,
  migrations, dependency updates and backup restoration.
- Use bounded request timeouts, backpressure, strict input limits, clear error
  codes and observable retry policies. Treat distributed lease guarantees
  conservatively; test against a real disposable server.
- Preserve public API compatibility and test optional extras independently.
  Do not remove a module solely because a static import scan misses it.

## Comparative benchmarks

The existing GitHub workflow runs the smoke comparison on retrieval/source and
dependency changes, with research runs on a schedule or explicit main dispatch.
The framework leaderboard must stay uninstrumented and report actual evidence
recall, MRR, ingestion and retrieval latency with run/commit/data/model provenance.
Profile separately; Rust is eligible only with matching semantics and a measured
end-to-end improvement. Never publish a synthetic fixture as a measurement.
Report per-category recall to diagnose quality gaps. Add repeat-run distributions,
p99, concurrent throughput, storage/resource usage, long-memory datasets,
temporal/contradiction and update/delete suites as separate validated workloads.
A public score is not proof of production capacity, provider support or answer
accuracy. Do not claim superiority until repeatable matched measurements demonstrate it.

See [Performance engineering](PERFORMANCE.md) for the current comparative
protocol, known limitations, and candidate-promotion criteria.
