# Quickstart

## Requirements

- **Python:** 3.11 or newer (CI runs 3.11 and 3.12; local verification also used 3.13).
- **Qdrant:** required vector store. Use the pinned supported release:
  `qdrant/qdrant:v1.20.4@sha256:82ffd84c4e2fff9634e7d2ef1e48c17f397585e0f96e6d90362b95c89d8e6439`.
  Bind development containers to localhost (`127.0.0.1`).
- **Optional infrastructure:** Redis (cache/coordination), PostgreSQL
  (distributed metadata), Ollama or a supported hosted LLM provider. None are
  required for local SDK or standalone SQLite use.
- **First-run downloads:** `BAAI/bge-small-en-v1.5` (embeddings) and
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker) are fetched from Hugging
  Face the first time unless already cached. `LLM_PROVIDER=none` disables LLM
  provider calls but **does not skip embedding/reranker downloads**. Override
  `EMBED_MODEL` / `RERANKER_MODEL`, set `ENABLE_RERANKING=false` to skip the
  reranker, or use a pre-populated Hugging Face cache for offline runs.

## 1. SDK quickstart (LLM-free, executable)

```bash
pip install hippocampai
docker run -d --name hippocampai-qdrant \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  qdrant/qdrant:v1.20.4@sha256:82ffd84c4e2fff9634e7d2ef1e48c17f397585e0f96e6d90362b95c89d8e6439
export LLM_PROVIDER=none
```

```python
from hippocampai import MemoryClient

client = MemoryClient(qdrant_url="http://127.0.0.1:6333")
memory = client.remember(
    "Alice prefers oat milk and works remotely on Tuesdays",
    user_id="alice",
    type="preference",
)
results = client.recall(
    "Where does Alice work and what does she drink?",
    user_id="alice",
    k=5,
)
if results:
    top = results[0]
    print(f"Found {len(results)} memories; top score {top.score:.3f}: {top.memory.text}")
else:
    print("No memories found")
```

Use an explicit `type` for deterministic classification when no LLM provider is
configured. `LLM_PROVIDER=none` avoids external LLM calls entirely; local
embedding/reranker models are still used unless reranking is disabled.

```bash
pip install "hippocampai[saas]"         # API server, auth, jobs, Celery stack
pip install "hippocampai[openai]"       # or anthropic / groq / mcp / parquet / postgres / rq
```

## 2. Provider configuration (optional)

Use provider names and environment variables; do not pass provider client
objects to `MemoryClient`.

```bash
# Local Ollama (default provider)
export LLM_PROVIDER=ollama
export LLM_MODEL=qwen2.5:7b-instruct
export LLM_BASE_URL=http://localhost:11434

# Hosted provider example (requires explicit cloud consent)
export LLM_PROVIDER=groq
export LLM_MODEL=llama-3.3-70b-versatile
export GROQ_API_KEY=...
export ALLOW_CLOUD=true
```

OpenAI-compatible presets (`vllm`, `sglang`, `lmstudio`, `litellm`, `openrouter`,
`deepseek`, `qwen`, `custom`) and fallback chains are documented in
[PROVIDERS.md](PROVIDERS.md) and [CONFIGURATION.md](CONFIGURATION.md).

## 3. REST API (standalone SQLite, single worker)

```bash
pip install "hippocampai[saas]"
export DEPLOYMENT_PROFILE=standalone
export DB_TYPE=sqlite
export CACHE_BACKEND=local
export SQLITE_PATH="$PWD/data/hippocampai_auth.db"
export JOBS_SQLITE_PATH="$PWD/data/hippocampai_jobs.db"
export QDRANT_URL=http://127.0.0.1:6333
export LLM_PROVIDER=none
export ENABLE_RERANKING=false   # optional fast local demo; omit to use reranker
uvicorn hippocampai.api.async_app:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s -X POST http://127.0.0.1:8000/v1/memories:remember \
  -H 'Content-Type: application/json' \
  -d '{"text":"Alice prefers oat milk","user_id":"alice","type":"preference"}'
curl -s -X POST http://127.0.0.1:8000/v1/memories:recall \
  -H 'Content-Type: application/json' \
  -d '{"query":"coffee preference","user_id":"alice","k":5}'
```

SQLite metadata, local cache and SQLite durable jobs require one API worker.
Full route reference: [SAAS_API_COMPLETE_REFERENCE.md](SAAS_API_COMPLETE_REFERENCE.md).
Interactive OpenAPI docs are at `http://127.0.0.1:8000/docs`.

## 4. Remote mode from Python

`MemoryClient` is the local SDK client. For a running API server use
`UnifiedMemoryClient` or `RemoteBackend`:

```python
from hippocampai import UnifiedMemoryClient

client = UnifiedMemoryClient(mode="remote", api_url="http://127.0.0.1:8000")
client.remember("Alice joined in January", user_id="alice")
print(client.recall("When did Alice join?", user_id="alice", k=5))
```

`RemoteBackend` can be used directly when only the backend interface is needed.
`redis_url` is not a `MemoryClient` constructor argument; set `REDIS_URL` in the
environment/Config when Redis is used. Standalone local mode needs no Redis.

## 5. Docker Compose stacks (accurate profiles)

`compose.core.yml` is the isolated **distributed staging profile** using
**PostgreSQL + Redis + Qdrant** (not SQLite standalone), bound to
`127.0.0.1:18000` with required secrets and `LLM_PROVIDER=none` by default:

```bash
cp .env.example .env   # set CORE_QDRANT_KEY, CORE_REDIS_PASSWORD, CORE_POSTGRES_PASSWORD
docker compose -f compose.core.yml up --build -d
curl http://127.0.0.1:18000/healthz
```

For a single-node SQLite API without PostgreSQL/Redis, use Section 3 above.
`docker-compose.yml` adds the React frontend, Celery worker/beat, Flower,
Prometheus and Grafana. Deployment profiles, security warnings and full stack
options are in [DEPLOYMENT.md](DEPLOYMENT.md) and
[Core stack notes](CORE_STACK_AND_RELEASE.md).

## 6. MCP server

```bash
pip install "hippocampai[mcp]"
QDRANT_URL=http://127.0.0.1:6333 LLM_PROVIDER=none hippocampai-mcp
```

See [MCP_SERVER.md](MCP_SERVER.md) for host configuration and remote auth.

## 7. Validate the quickstart

`python scripts/verify_quickstart.py` executes the primary SDK example and the
README quickstart code block against a disposable local Qdrant/SQLite state, plus
a standalone REST remember/recall smoke test. CI runs it against a local Qdrant
service; use unique disposable collections and never point tests at production
data.
