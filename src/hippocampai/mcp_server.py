"""Model Context Protocol (MCP) server for HippocampAI.

Exposes :class:`~hippocampai.client.MemoryClient` as six MCP tools (``remember``,
``recall``, ``get_memories``, ``get_memory``, ``update_memory``, ``delete_memory``) so any MCP host,
such as Claude Code or Cursor, can use HippocampAI as its long-term memory.

The server speaks stdio only: the host starts it as a local subprocess. It serves a
single user, chosen at startup. ``user_id`` is deliberately not a tool argument, so
the model on the other end cannot ask for another user's memories.

Example:
    $ pip install "hippocampai[mcp]"
    $ hippocampai-mcp --user-id alice
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The HippocampAI MCP server requires the 'mcp' package (2.x). Install it with: "
        'pip install "hippocampai[mcp]"'
    ) from exc

from hippocampai.models.memory import Memory, MemoryType
from hippocampai.vector.write_lock import WriteLockError

logger = logging.getLogger(__name__)

ENV_USER_ID = "HIPPOCAMPAI_USER_ID"
ENV_AUTH_TOKEN = "MCP_AUTH_TOKEN"
ENV_ALLOWED_TOOLS = "MCP_ALLOWED_TOOLS"
ENV_READ_ONLY = "MCP_READ_ONLY"
ENV_TRANSPORT = "MCP_TRANSPORT"
ENV_HOST = "MCP_HOST"
ENV_PORT = "MCP_PORT"
TOOL_NAMES = frozenset(
    {
        "remember",
        "recall",
        "assemble_context",
        "get_memories",
        "get_memory",
        "update_memory",
        "delete_memory",
    }
)
READ_ONLY_TOOLS = frozenset({"recall", "assemble_context", "get_memories", "get_memory"})


def _is_loopback_host(host: str) -> bool:
    normalized = (host or "").strip().lower()
    if normalized in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _parse_allowed_tools(raw: Optional[str]) -> Optional[set[str]]:
    if raw is None or not raw.strip():
        return None
    names = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = names - TOOL_NAMES
    if unknown:
        raise ValueError(f"Unknown MCP tool(s): {sorted(unknown)}")
    return names


INSTRUCTIONS = (
    "Long-term memory for the current user. Call `recall` before answering when past "
    "preferences, facts or decisions could matter. Call `remember` when the user shares "
    "something worth keeping across sessions. Use the ids returned by `recall` or "
    "`get_memories` with `update_memory` and `delete_memory`."
)

Importance = Annotated[float, Field(ge=0, le=10, description="Importance from 0 to 10.")]
MemoryId = Annotated[str, Field(min_length=1, description="Id of an existing memory.")]


class MemoryRecord(BaseModel):
    """The parts of a memory that are useful to an MCP host."""

    id: str
    text: str
    type: MemoryType
    importance: float
    tags: list[str]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_memory(cls, memory: Memory) -> MemoryRecord:
        return cls(**memory.model_dump(include=set(cls.model_fields)))


class RecalledMemory(MemoryRecord):
    """A memory with its relevance to the query."""

    score: float


class RememberResult(BaseModel):
    """Outcome of ``remember``."""

    status: Literal["created", "matched_existing"] = Field(
        description="matched_existing means a similar memory was kept or updated instead of "
        "adding a new one; check its text to see what is stored."
    )
    memory: MemoryRecord


class RecallResult(BaseModel):
    """Outcome of ``recall``."""

    memories: list[RecalledMemory]
    reminders: list[str] = Field(
        description="Reminders triggered by this query. They are not stored memories, so "
        "they have no id and cannot be updated or deleted."
    )


class ContextResult(BaseModel):
    """Hard-budgeted ready-to-use context assembled for an LLM prompt."""

    context: str
    citations: list[str]
    token_count: int
    item_count: int


class DeleteResult(BaseModel):
    """Outcome of ``delete_memory``."""

    deleted_id: str


def _default_client_factory() -> Any:
    from hippocampai.client import MemoryClient

    return MemoryClient()


def build_server(
    user_id: str,
    client_factory: Callable[[], Any] = _default_client_factory,
    *,
    allowed_tools: Optional[set[str]] = None,
    read_only: bool = False,
) -> MCPServer[Any]:
    """Build an MCP server whose tools act on ``user_id``'s memories only.

    Args:
        user_id: The only user whose memories the tools can read or change.
        client_factory: Creates the ``MemoryClient``. Called once, on the first tool
            call, because loading the embedding models can take longer than a host is
            willing to wait for the MCP handshake.
        allowed_tools: Optional explicit allowlist restricting exposed tools.
        read_only: Expose only read tools (``recall``, ``get_memories``, ``get_memory``).
    """
    if not user_id.strip():
        raise ValueError("user_id must not be empty")
    if allowed_tools is not None:
        unknown = set(allowed_tools) - TOOL_NAMES
        if unknown:
            raise ValueError(f"Unknown MCP tool(s): {sorted(unknown)}")

    # The SDK runs these synchronous tools in worker threads. MemoryClient is not
    # documented as thread-safe, so the lock lets one call through at a time.
    lock = threading.Lock()
    cached_client: Any = None

    def get_client() -> Any:
        """Return the shared client, creating it if needed. Call with ``lock`` held."""
        nonlocal cached_client
        if cached_client is None:
            try:
                cached_client = client_factory()
            except Exception as exc:
                logger.exception("Could not start the HippocampAI engine")
                raise ToolError(
                    "HippocampAI could not start. Check that Qdrant is running and that "
                    "QDRANT_URL is correct; the server log has the details."
                ) from exc
        return cached_client

    @contextmanager
    def engine() -> Iterator[Any]:
        """Yield the client for one operation, reporting engine failures as tool errors."""
        with lock:
            client = get_client()
            try:
                yield client
            except ToolError:
                raise
            except WriteLockError as exc:
                raise ToolError(
                    "Nothing was changed, because another program is writing to this user's "
                    "memories. Try again."
                ) from exc
            except Exception as exc:
                logger.exception("HippocampAI operation failed")
                raise ToolError(
                    "The memory store failed, so this did not complete. This does not mean "
                    "that the memory is missing. The server log has the details."
                ) from exc

    def require_owned(client: Any, memory_id: str) -> Memory:
        """Return the memory or fail with one indistinguishable not-found error.

        ``MemoryClient.update_memory`` does not check ownership itself. A missing memory
        and another user's memory give the same error, so ids cannot be probed.
        """
        not_found = ToolError(f"No memory found with id {memory_id!r}.")
        try:
            UUID(memory_id)
        except ValueError:
            # Qdrant rejects these as bad requests, which would look like an outage
            raise not_found from None
        memory = client.get_memory(memory_id, raise_on_error=True)
        if memory is None or memory.user_id != user_id:
            raise not_found
        return memory

    server: MCPServer[Any] = MCPServer("hippocampai", instructions=INSTRUCTIONS)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, open_world_hint=False
        )
    )
    def remember(
        text: Annotated[str, Field(min_length=1, description="What to remember.")],
        type: Annotated[
            MemoryType, Field(description="Suggested type; the engine may reclassify the memory.")
        ] = MemoryType.FACT,
        importance: Optional[Importance] = None,
        tags: Optional[list[str]] = None,
        ttl_days: Annotated[
            Optional[int], Field(ge=1, description="Days until the memory expires.")
        ] = None,
    ) -> RememberResult:
        """Store something about the user for future sessions.

        Text that closely matches an existing memory may be merged into it, or skipped.
        """
        if not text.strip():
            raise ToolError("text must not be blank.")
        with engine() as client:
            max_chars = int(getattr(getattr(client, "config", None), "max_memory_text_chars", 1_000_000))
            if len(text) > max_chars:
                raise ToolError(f"text exceeds maximum length of {max_chars} characters.")
            started_at = datetime.now(timezone.utc)
            memory = client.remember(
                text=text,
                user_id=user_id,
                type=type.value,
                importance=importance,
                tags=tags,
                ttl_days=ttl_days,
            )
        is_new = memory.created_at >= started_at
        return RememberResult(
            status="created" if is_new else "matched_existing",
            memory=MemoryRecord.from_memory(memory),
        )

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def recall(
        query: Annotated[str, Field(min_length=1, description="What to look for.")],
        k: Annotated[int, Field(ge=1, le=50, description="Maximum number of results.")] = 5,
    ) -> RecallResult:
        """Search the user's memories by meaning and keywords, best match first."""
        with engine() as client:
            config = getattr(client, "config", None)
            from hippocampai.retrieval.query_plan import query_within_limits

            if not query_within_limits(
                query,
                max_chars=int(getattr(config, "query_max_chars", 4096)),
                max_tokens=int(getattr(config, "query_max_tokens", 512)),
            ):
                raise ToolError("query exceeds configured size budget.")
            results = client.recall(query=query, user_id=user_id, k=k)
        memories: list[RecalledMemory] = []
        reminders: list[str] = []
        for result in results:
            if result.memory.metadata.get("prospective_intent_id"):
                reminders.append(result.memory.text)
                continue
            record = MemoryRecord.from_memory(result.memory)
            memories.append(RecalledMemory(**record.model_dump(), score=result.score))
        return RecallResult(memories=memories, reminders=reminders)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def assemble_context(
        query: Annotated[str, Field(min_length=1, description="What context to assemble.")],
        token_budget: Annotated[
            int, Field(ge=100, le=100000, description="Hard maximum output token budget.")
        ] = 4000,
        max_items: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> ContextResult:
        """Assemble LLM-ready context within a hard token budget."""
        with engine() as client:
            config = getattr(client, "config", None)
            from hippocampai.context.assembler import count_context_tokens
            from hippocampai.retrieval.query_plan import query_within_limits

            if not query_within_limits(
                query,
                max_chars=int(getattr(config, "query_max_chars", 4096)),
                max_tokens=int(getattr(config, "query_max_tokens", 512)),
            ):
                raise ToolError("query exceeds configured size budget.")
            pack = client.assemble_context(
                query=query,
                user_id=user_id,
                token_budget=token_budget,
                max_items=max_items,
            )
        actual_tokens = count_context_tokens(pack.final_context_text, client=client)
        if actual_tokens > token_budget or int(pack.total_tokens or 0) > token_budget:
            raise ToolError("Assembled context exceeded the hard token budget.")
        return ContextResult(
            context=pack.final_context_text,
            citations=list(pack.citations),
            token_count=actual_tokens,
            item_count=len(pack.selected_items),
        )

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def get_memories(
        type: Optional[MemoryType] = None,
        tags: Annotated[
            Optional[list[str]], Field(description="Only memories with any of these tags.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Maximum number of results.")] = 50,
    ) -> list[MemoryRecord]:
        """List the user's memories, newest first, without a search query."""
        filters: dict[str, Any] = {}
        if type is not None:
            filters["type"] = type.value
        if tags:
            filters["tags"] = tags
        with engine() as client:
            memories = client.get_memories(
                user_id=user_id, filters=filters, limit=limit, raise_on_error=True
            )
        return [MemoryRecord.from_memory(memory) for memory in memories]

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def get_memory(memory_id: MemoryId) -> MemoryRecord:
        """Fetch one memory by id; only memories owned by this server's user are visible."""
        with engine() as client:
            memory = require_owned(client, memory_id)
        return MemoryRecord.from_memory(memory)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
        )
    )
    def update_memory(
        memory_id: MemoryId,
        text: Optional[str] = None,
        importance: Optional[Importance] = None,
        tags: Annotated[
            Optional[list[str]], Field(description="Replaces the existing tags.")
        ] = None,
    ) -> MemoryRecord:
        """Change the text, importance or tags of one memory. Omitted fields are kept."""
        if text is None and importance is None and tags is None:
            raise ToolError("Nothing to update: pass text, importance or tags.")
        if text is not None and not text.strip():
            raise ToolError("text must not be blank.")
        with engine() as client, client.write_lock(user_id):
            if text is not None:
                max_chars = int(
                    getattr(
                        getattr(client, "config", None), "max_memory_text_chars", 1_000_000
                    )
                )
                if len(text) > max_chars:
                    raise ToolError(
                        f"text exceeds maximum length of {max_chars} characters."
                    )
            require_owned(client, memory_id)
            memory = client.update_memory(
                memory_id=memory_id,
                text=text,
                importance=importance,
                tags=tags,
                raise_on_error=True,
            )
        if memory is None:
            raise ToolError(f"Memory {memory_id!r} was deleted before it could be updated.")
        return MemoryRecord.from_memory(memory)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
        )
    )
    def delete_memory(memory_id: MemoryId) -> DeleteResult:
        """Permanently delete one memory. This cannot be undone."""
        with engine() as client, client.write_lock(user_id):
            require_owned(client, memory_id)
            deleted = client.delete_memory(memory_id, user_id=user_id, raise_on_error=True)
        if not deleted:
            raise ToolError(f"Memory {memory_id!r} was already deleted.")
        return DeleteResult(deleted_id=memory_id)

    if allowed_tools is not None:
        effective_allowed = set(allowed_tools)
        if read_only:
            effective_allowed &= READ_ONLY_TOOLS
        for name in TOOL_NAMES - effective_allowed:
            server.remove_tool(name)
    elif read_only:
        for name in TOOL_NAMES - READ_ONLY_TOOLS:
            server.remove_tool(name)

    return server


def build_remote_app(
    server: MCPServer[Any],
    *,
    transport: str = "streamable-http",
    host: str = "127.0.0.1",
    streamable_http_path: str = "/mcp",
    auth_token: Optional[str] = None,
) -> Any:
    """Build a remote MCP ASGI app with explicit bearer-token auth policy.

    Non-loopback binds require ``MCP_AUTH_TOKEN``. When a token is provided
    (even on loopback), every HTTP request must present
    ``Authorization: Bearer <token>``.
    """
    if transport not in {"sse", "streamable-http"}:
        raise ValueError("Remote MCP transport must be 'sse' or 'streamable-http'")
    if not auth_token and not _is_loopback_host(host):
        raise ValueError(
            "MCP_AUTH_TOKEN is required when binding the MCP server to a non-loopback host"
        )
    if transport == "streamable-http":
        app = server.streamable_http_app(
            streamable_http_path=streamable_http_path,
            host=host,
        )
    else:
        app = server.sse_app(host=host)
    if auth_token:
        from hippocampai.mcp_auth import BearerTokenMiddleware

        app.add_middleware(BearerTokenMiddleware, token=auth_token)
    return app


def main(argv: Optional[list[str]] = None) -> None:
    """Run the MCP server over stdio (default) or an authenticated remote transport."""
    parser = argparse.ArgumentParser(
        prog="hippocampai-mcp",
        description="Serve HippocampAI memory to a local MCP host over stdio.",
    )
    parser.add_argument(
        "--user-id",
        default=os.getenv(ENV_USER_ID),
        help=f"User whose memories are served (default: ${ENV_USER_ID}).",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=os.getenv(ENV_TRANSPORT, "stdio"),
        help=f"MCP transport (default: stdio or ${ENV_TRANSPORT}).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv(ENV_HOST, "127.0.0.1"),
        help=f"Host for remote transports (default: 127.0.0.1 or ${ENV_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv(ENV_PORT, "8000")),
        help=f"Port for remote transports (default: 8000 or ${ENV_PORT}).",
    )
    parser.add_argument(
        "--path",
        default="/mcp",
        help="Streamable HTTP path for the remote MCP transport.",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=os.getenv(ENV_READ_ONLY, "false").lower() == "true",
        help="Expose only recall, get_memories and get_memory tools.",
    )
    parser.add_argument(
        "--allowed-tools",
        default=os.getenv(ENV_ALLOWED_TOOLS),
        help="Comma-separated allowlist of MCP tool names (or MCP_ALLOWED_TOOLS).",
    )
    args = parser.parse_args(argv)
    if not args.user_id or not args.user_id.strip():
        parser.error(f"a user is required: pass --user-id or set {ENV_USER_ID}")
    try:
        allowed_tools = _parse_allowed_tools(args.allowed_tools)
    except ValueError as exc:
        parser.error(str(exc))
    server = build_server(
        user_id=args.user_id,
        allowed_tools=allowed_tools,
        read_only=args.read_only,
    )
    if args.transport == "stdio":
        server.run(transport="stdio")
        return
    app = build_remote_app(
        server,
        transport=args.transport,
        host=args.host,
        streamable_http_path=args.path,
        auth_token=os.getenv(ENV_AUTH_TOKEN),
    )
    import uvicorn

    logger.warning(
        "Starting remote MCP transport=%s host=%s port=%s auth=%s",
        args.transport,
        args.host,
        args.port,
        "bearer" if os.getenv(ENV_AUTH_TOKEN) else "none(loopback)",
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
