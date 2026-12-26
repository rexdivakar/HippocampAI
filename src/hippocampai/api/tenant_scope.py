"""Explicit tenant and API-key scope checks for core memory HTTP routes.

Trusted local mode remains unchanged. Authenticated requests must use the
server-validated principal; client-supplied identity never grants authority.
"""

import os
from typing import Any, Optional

from fastapi import HTTPException, Request


def authenticated_owner(request: Request, *, write: bool) -> Optional[str]:
    enabled = os.getenv("USER_AUTH_ENABLED", "false").lower() == "true" or bool(
        getattr(request.app.state, "user_auth_enabled", False)
    )
    local = getattr(request.state, "is_local_mode", None)
    actor = getattr(request.state, "user_id", None)
    if local is False and actor:
        scope = "memories:write" if write else "memories:read"
        if scope not in (getattr(request.state, "scopes", None) or []):
            raise HTTPException(status_code=403, detail="Insufficient API key scope")
        return str(actor)
    if enabled or local is False:
        raise HTTPException(status_code=401, detail="Authenticated user required")
    return None


def require_owner(actor: str, supplied: Any) -> None:
    if supplied != actor:
        raise HTTPException(status_code=403, detail="User scope mismatch")


async def _body(request: Request) -> dict[str, Any]:
    if not await request.body():
        return {}
    try:
        body = await request.json()
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object")
    return body


async def _require_body_owner(request: Request, *, write: bool) -> None:
    actor = authenticated_owner(request, write=write)
    if actor is None:
        return
    if "user_id" in request.query_params:
        require_owner(actor, request.query_params["user_id"])
    if "user_id" in request.path_params:
        require_owner(actor, request.path_params["user_id"])
    body = await _body(request)
    require_owner(actor, body.get("user_id"))
    filters = body.get("filters")
    if isinstance(filters, dict) and "user_id" in filters:
        require_owner(actor, filters["user_id"])


async def require_read_user(request: Request) -> None:
    await _require_body_owner(request, write=False)


async def require_write_user(request: Request) -> None:
    await _require_body_owner(request, write=True)


async def require_query_user(request: Request) -> None:
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        if "user_id" in request.query_params:
            require_owner(actor, request.query_params["user_id"])
        if "user_id" in request.path_params:
            require_owner(actor, request.path_params["user_id"])


async def require_batch_create_users(request: Request) -> None:
    actor = authenticated_owner(request, write=True)
    if actor is None:
        return
    body = await _body(request)
    memories = body.get("memories")
    if not isinstance(memories, list):
        raise HTTPException(status_code=422, detail="Expected a memory list")
    for memory in memories:
        if not isinstance(memory, dict):
            raise HTTPException(status_code=422, detail="Invalid memory")
        require_owner(actor, memory.get("user_id"))


async def owned_memory_ids(request: Request, *, write: bool) -> tuple[Optional[str], list[str]]:
    """Extract identifiers for explicitly guarded path or batch routes."""
    actor = authenticated_owner(request, write=write)
    if actor is None:
        return None, []
    if "user_id" in request.query_params:
        require_owner(actor, request.query_params["user_id"])
    body = await _body(request)
    if body.get("user_id") is not None:
        require_owner(actor, body["user_id"])
    if "memory_id" in request.path_params:
        ids = [request.path_params["memory_id"]]
    elif "memory_id" in body:
        ids = [body["memory_id"]]
    elif "memory_ids" in body:
        ids = body["memory_ids"]
    else:
        updates = body.get("updates")
        if not isinstance(updates, list) or not all(isinstance(item, dict) for item in updates):
            raise HTTPException(status_code=422, detail="Expected memory identifiers")
        ids = [item.get("memory_id") for item in updates]
    if not isinstance(ids, list) or not all(isinstance(mid, str) and mid for mid in ids):
        raise HTTPException(status_code=422, detail="Invalid memory identifiers")
    return actor, list(dict.fromkeys(ids))


def require_memory_owner(actor: str, memory: Any) -> None:
    # Use the same response for a missing ID and an ID owned by someone else.
    if memory is None or memory.user_id != actor:
        raise HTTPException(status_code=404, detail="Memory not found")


async def deny_global_cleanup(request: Request) -> None:
    if authenticated_owner(request, write=True) is not None:
        raise HTTPException(status_code=403, detail="Use user-scoped cleanup")
