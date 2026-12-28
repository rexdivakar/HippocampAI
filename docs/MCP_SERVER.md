# MCP Server

HippocampAI ships a [Model Context Protocol](https://modelcontextprotocol.io) server, so
MCP hosts such as Claude Code and Cursor can use it as long-term memory.

The default transport is local stdio: the host starts it as a subprocess. Operators can
opt into `streamable-http` or `sse` for remote hosts with explicit bearer-token auth and
tool allowlists; non-loopback binds refuse to start without `MCP_AUTH_TOKEN`.

## Install

```bash
pip install "hippocampai[mcp]"
docker run -d -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.20.4
```

## Connect a host

Claude Code:

```bash
claude mcp add hippocampai --env HIPPOCAMPAI_USER_ID=alice -- hippocampai-mcp
```

Hosts configured with JSON, such as Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "hippocampai": {
      "command": "hippocampai-mcp",
      "env": {
        "HIPPOCAMPAI_USER_ID": "alice",
        "QDRANT_URL": "http://localhost:6333"
      }
    }
  }
}
```

If the host cannot find `hippocampai-mcp`, use its absolute path (`which hippocampai-mcp`).

## Configuration

| Setting | Required | Description |
|---|---|---|
| `--user-id` or `HIPPOCAMPAI_USER_ID` | Yes | The user whose memories are served |
| `QDRANT_URL`, `QDRANT_API_KEY`, `LLM_PROVIDER`, ... | No | The usual [configuration](CONFIGURATION.md) |
| `--transport` / `MCP_TRANSPORT` | No | `stdio` (default), `streamable-http`, or `sse` |
| `--host` / `MCP_HOST`, `--port` / `MCP_PORT` | No | Bind address for remote transports (default `127.0.0.1:8000`) |
| `MCP_AUTH_TOKEN` | Required for non-loopback remote binds | Static bearer token required on every HTTP request; pass via environment, never CLI args |
| `--read-only` / `MCP_READ_ONLY` | No | Expose only `recall`, `get_memories` and `get_memory` |
| `--allowed-tools` / `MCP_ALLOWED_TOOLS` | No | Comma-separated tool allowlist, intersected with read-only restrictions when both are set |

Remote example:

```bash
MCP_AUTH_TOKEN="$(openssl rand -hex 32)" \
  hippocampai-mcp --user-id alice --transport streamable-http --host 127.0.0.1 --port 8000
```

Clients must send `Authorization: Bearer <MCP_AUTH_TOKEN>`. Remote mode is an explicit
operator choice; stdio remains the default and its local single-user trust model is
unchanged.

The engine loads on the first tool call, not at startup, so that call is slower. The very
first run also downloads the embedding and reranker models.

## Tools

| Tool | What it does |
|---|---|
| `remember` | Store a memory, with optional `type`, `importance` (0-10), `tags` and `ttl_days` |
| `recall` | Search memories by meaning and keywords |
| `get_memories` | List memories, newest first, optionally by `type` or `tags` |
| `get_memory` | Fetch one owned memory by id |
| `update_memory` | Change the `text`, `importance` or `tags` of one memory |
| `delete_memory` | Permanently delete one memory |

`remember` returns the stored `memory` and a `status`:

- `created`: a new memory was added.
- `matched_existing`: an exact, active, same-scope identity was found. The returned memory is the existing stored record.

`recall` returns `memories` and `reminders`. Reminders come from prospective memory, if it
is enabled. They are not stored memories, so they have no id and cannot be changed.

The engine may also reclassify a memory's `type` and add tags of its own.

## Whose memories can it reach?

Only those of the user set at startup. `user_id` is not a tool argument, and
`update_memory` and `delete_memory` refuse ids that belong to anyone else.

This keeps the model within one user's memories. It is not authentication for stdio: whoever can
start the server can choose its user, and Qdrant has its own access control. For remote
transports, require `MCP_AUTH_TOKEN`, bind behind TLS/reverse-proxy controls, and restrict
exposed tools with `--read-only` / `--allowed-tools`. Tool allowlists are authorization
conveniences, not a replacement for per-user identity federation.

## Several hosts at once

Each host starts its own server process. The per-user lease coordinates participating writers sharing the same Qdrant installation. This is not a transaction or a fencing guarantee against a suspended writer. Validate concurrency and lease behavior for your deployment.

The lock is kept in Qdrant, in a collection named after the facts collection with `_locks`
added. If a writer crashes while holding it, the next one takes over after 30 seconds.

## Troubleshooting

- **"HippocampAI could not start"**: check that Qdrant is running and `QDRANT_URL` is correct.
- **"The memory store failed"**: Qdrant or the engine returned an error. The memory may
  still exist.
- **Logs**: the server logs to stderr, which most hosts show in their MCP log view.


**Server requirement:** distributed write locks require Qdrant server 1.16 or newer with conditional upsert support. Verify multi-process behavior before production use. Remembering a similar fact does not implicitly merge or overwrite it.
