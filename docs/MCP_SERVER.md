# MCP Server

HippocampAI ships a [Model Context Protocol](https://modelcontextprotocol.io) server, so
MCP hosts such as Claude Code and Cursor can use it as long-term memory.

The server runs locally over stdio: the host starts it as a subprocess. There is no
network transport.

## Install

```bash
pip install "hippocampai[mcp]"
docker run -d -p 6333:6333 qdrant/qdrant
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

The engine loads on the first tool call, not at startup, so that call is slower. The very
first run also downloads the embedding and reranker models.

## Tools

| Tool | What it does |
|---|---|
| `remember` | Store a memory, with optional `type`, `importance` (0-10), `tags` and `ttl_days` |
| `recall` | Search memories by meaning and keywords |
| `get_memories` | List memories, newest first, optionally by `type` or `tags` |
| `update_memory` | Change the `text`, `importance` or `tags` of one memory |
| `delete_memory` | Permanently delete one memory |

`remember` returns a `status`:

- `created`: a new memory was stored under the returned `id`.
- `matched_existing`: the text was close to an existing memory, so the engine merged or
  skipped it. `id` is null when the engine does not report which memory it matched.

The engine may also reclassify a memory's `type` and add tags of its own.

## Whose memories can it reach?

Only those of the user set at startup. `user_id` is not a tool argument, and
`update_memory` and `delete_memory` refuse ids that belong to anyone else.

This keeps the model within one user's memories. It is not authentication: whoever can
start the server can choose its user, and Qdrant has its own access control. Serving
several users over a network would need authentication first.

## Troubleshooting

- **"HippocampAI could not start"**: check that Qdrant is running and `QDRANT_URL` is correct.
- **Logs**: the server logs to stderr, which most hosts show in their MCP log view.
