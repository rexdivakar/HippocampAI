# Getting Started

This guide covers installation, local SDK usage, provider configuration,
standalone/REST deployment and next steps. For a shorter path see
[QUICKSTART.md](QUICKSTART.md).

## 1. Install and start Qdrant

```bash
pip install hippocampai
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

Requirements: Python 3.11+, Qdrant server. Optional: Redis, PostgreSQL, Ollama
or hosted LLM credentials. First run downloads the embedding model
(`BAAI/bge-small-en-v1.5`) and reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) from Hugging Face unless cached.
Set `EMBED_MODEL`/`RERANKER_MODEL` to override or `ENABLE_RERANKING=false` to
skip reranking. `LLM_PROVIDER=none` disables LLM calls.

Optional extras (see `pyproject.toml`):

```bash
pip install "hippocampai[saas]"        # FastAPI API, auth, Celery/Redis stack
pip install "hippocampai[openai]"      # OpenAI adapter (also anthropic/groq)
pip install "hippocampai[mcp]"         # local MCP server host
pip install "hippocampai[parquet]"     # Parquet export/import
pip install "hippocampai[postgres]"    # PostgreSQL metadata/migrations
```

## 2. SDK usage

```python
from hippocampai import MemoryClient

client = MemoryClient(qdrant_url="http://localhost:6333")

memory = client.remember(
    text="Alice prefers oat milk and works remotely on Tuesdays",
    user_id="alice",
    type="preference",
    tags=["preferences", "schedule"],
)
results = client.recall("Where does Alice work?", user_id="alice", k=5)
for result in results:
    print(result.memory.text, result.score)

updated = client.update_memory(memory.id, importance=7.0)
print(client.get_memories(user_id="alice", limit=10))
client.delete_memory(memory.id)
```

`MemoryClient` writes to Qdrant and uses SQLite metadata/local cache by default.
`redis_url` is a `Config`/environment (`REDIS_URL`) setting, not a
`MemoryClient` keyword; pass `config=Config(...)` for advanced overrides.
Provider selection uses provider names (`"ollama"`, `"openai"`, `"groq"`,
`"anthropic"`, `"none"`), not provider objects:

```python
from hippocampai import MemoryClient
from hippocampai.config import Config

config = Config(
    qdrant_url="http://localhost:6333",
    cache_backend="local",
    llm_provider="groq",
    llm_model="llama-3.3-70b-versatile",
    allow_cloud=True,
)
client = MemoryClient(config=config)
```

Set provider keys in the environment (`GROQ_API_KEY`, `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`) or inject them via your deployment secret manager. For
local Ollama use `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen2.5:7b-instruct`,
`LLM_BASE_URL=http://localhost:11434`. For no-LLM retrieval use
`LLM_PROVIDER=none`.

### Remote mode

`MemoryClient` is the local SDK client. Use `UnifiedMemoryClient` or
`RemoteBackend` when talking to a running API server:

```python
from hippocampai import UnifiedMemoryClient

client = UnifiedMemoryClient(mode="remote", api_url="http://localhost:8000")
client.remember("Alice joined in January", user_id="alice")
print(client.recall("When did Alice join?", user_id="alice", k=5))
```

## 3. Start the REST API

```bash
pip install "hippocampai[saas]"
export DEPLOYMENT_PROFILE=standalone DB_TYPE=sqlite CACHE_BACKEND=local
export SQLITE_PATH="$PWD/data/hippocampai_auth.db"
export JOBS_SQLITE_PATH="$PWD/data/hippocampai_jobs.db"
export QDRANT_URL=http://localhost:6333 USER_AUTH_ENABLED=false LLM_PROVIDER=none
uvicorn hippocampai.api.async_app:app --host 127.0.0.1 --port 8000
```

Verify and call the API:

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/metrics | head
curl -s -X POST http://127.0.0.1:8000/v1/memories:remember \
  -H 'Content-Type: application/json' \
  -d '{"text":"Alice prefers oat milk","user_id":"alice","type":"preference"}'
```

Full REST reference: [SAAS_API_COMPLETE_REFERENCE.md](SAAS_API_COMPLETE_REFERENCE.md).
Compose/deployment options: [DEPLOYMENT.md](DEPLOYMENT.md).

## 4. Configuration

All environment variables and defaults are generated from the Pydantic schemas
in [CONFIGURATION.md](CONFIGURATION.md). `.env` files or shell variables are
loaded case-insensitively. Validate deployment settings with:

```bash
python -m hippocampai.deployment --json profile
```

## 5. Sessions, graph, context and lifecycle

```python
from hippocampai.graph import RelationType

session = client.create_session(user_id="alice", title="Planning")
client.track_session_message(
    session.id,
    "Alice works remotely on Tuesdays",
    user_id="alice",
    type="fact",
)

first = client.remember("Alice uses Python", user_id="alice", type="fact")
second = client.remember("Alice uses Python for data analysis", user_id="alice", type="fact")
client.add_relationship(first.id, second.id, RelationType.RELATED_TO)

context = client.assemble_context(
    query="What does Alice prefer?",
    user_id="alice",
    token_budget=2000,
)
```

Advanced features are documented in [FEATURES.md](FEATURES.md),
[context_assembly.md](context_assembly.md), [bi_temporal.md](bi_temporal.md),
[SESSION_MANAGEMENT.md](SESSION_MANAGEMENT.md) and
[MEMORY_MANAGEMENT.md](MEMORY_MANAGEMENT.md).

## 6. Examples and next steps

- Run examples from [`examples/`](../examples/README.md), for example
  `python examples/01_basic_usage.py` (requires local Qdrant).
- Configure providers: [PROVIDERS.md](PROVIDERS.md)
- Inspect benchmarks and known blockers: [Benchmarks](benchmarks.md) and
  [Benchmark methodology](benchmarks/METHODOLOGY.md)
- Deploy: [DEPLOYMENT.md](DEPLOYMENT.md) and [SECURITY.md](SECURITY.md)

For troubleshooting, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md). Historical
reports are archived under [archive/](archive/README.md).
