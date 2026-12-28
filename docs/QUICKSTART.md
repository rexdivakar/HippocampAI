# Quickstart

## Requirements

- **Python:** 3.11 or newer (tested on 3.11 and 3.12; local verification also used 3.13).
- **Qdrant:** required vector store. Local server is started with
  `docker run -d --name qdrant -p 6333:6333 qdrant/qdrant` (tested with v1.20.4).
- **Optional infrastructure:** Redis (cache/coordination), PostgreSQL
  (distributed metadata), Ollama or a supported hosted LLM provider.
- **First-run downloads:** `BAAI/bge-small-en-v1.5` (embeddings) and
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker) are fetched from Hugging
  Face the first time unless already cached. Set `EMBED_MODEL` /
  `RERANKER_MODEL` to use alternatives or `ENABLE_RERANKING=false` to disable
  reranking. `LLM_PROVIDER=none` runs retrieval without any LLM.

## 1. SDK quickstart

```bash
pip install hippocampai
```

```python
from hippocampai import MemoryClient

# Reads Qdrant URL and other settings from env/.env; explicit overrides below.
client = MemoryClient(qdrant_url="http://localhost:6333")

memory = client.remember(
    text="Alice prefers oat milk and works remotely on Tuesdays",
    user_id="alice",
    type="preference",
    tags=["preferences", "schedule"],
)

results = client.recall("Where does Alice work and what does she drink?", user_id="alice", k=5)
for result in results:
    print(result.score, result.memory.text)
```

Use `type` explicitly for deterministic classification. Without an LLM provider
the classifier falls back safely; set `LLM_PROVIDER=none` to avoid external LLM
calls entirely.

```bash
# Core package installs 14 runtime dependencies (see pyproject.toml).
pip install "hippocampai[saas]"         # API server, auth, jobs, Celery stack
pip install "hippocampai[openai]"      # or anthropic / groq / mcp / parquet / postgres / rq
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

## 3. REST API (standalone)

```bash
pip install "hippocampai[saas]"
export DEPLOYMENT_PROFILE=standalone
export DB_TYPE=sqlite
export CACHE_BACKEND=local
export SQLITE_PATH="$PWD/data/hippocampai_auth.db"
export JOBS_SQLITE_PATH="$PWD/data/hippocampai_jobs.db"
export QDRANT_URL=http://localhost:6333
export LLM_PROVIDER=none
uvicorn hippocampai.api.async_app:app --host 127.0.0.1 --port 8000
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

Full route reference: [SAAS_API_COMPLETE_REFERENCE.md](SAAS_API_COMPLETE_REFERENCE.md).
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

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
environment/Config when Redis is used (standalone local mode uses the local
cache backend and needs no Redis).

## 5. Docker Compose (isolated stack)

```bash
cp .env.example .env   # set required secrets in .env
docker compose -f compose.core.yml up --build -d
curl http://127.0.0.1:18000/healthz
```

Deployment profiles, security warnings and the full stack options are in
[DEPLOYMENT.md](DEPLOYMENT.md) and [Core stack notes](CORE_STACK_AND_RELEASE.md).

## 6. MCP server

```bash
pip install "hippocampai[mcp]"
QDRANT_URL=http://localhost:6333 hippocampai-mcp
```

See [MCP_SERVER.md](MCP_SERVER.md) for host configuration and remote auth.
