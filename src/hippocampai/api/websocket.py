"""WebSocket support for real-time updates."""

import logging
import os
from datetime import datetime
from typing import Any, Optional

import socketio

from hippocampai.config import get_config

logger = logging.getLogger(__name__)

# Authentication hooks populated by the API lifespan when auth is enabled.
_auth_service: Any = None
_user_auth_enabled: Optional[bool] = None

# Create Socket.IO server
sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins=get_config().cors_origins,
    logger=True,
    engineio_logger=True,
    allow_upgrades=True,
    ping_timeout=60,
    ping_interval=25,
    max_http_buffer_size=1000000,
)

# Store connected clients and their subscriptions
# Format: {sid: {"user_id": str, "authenticated": bool, "subscribed_user": str|None, ...}}
connected_clients: dict[str, dict[str, Any]] = {}

SUBSCRIBE_SCOPE = "memories:read"


def _lookup_agent_owner(agent_id: str) -> Optional[str]:
    """Return owning user_id for an agent id, or None when unknown."""
    try:
        from hippocampai.api.deps import get_memory_client

        client = get_memory_client()
        agent = client.multiagent.get_agent(agent_id)
        return str(agent.user_id) if agent is not None else None
    except Exception:  # noqa: BLE001
        logger.warning("Could not resolve agent ownership for %s", agent_id, exc_info=True)
        return None


def _lookup_space(space_id: str) -> Any:
    try:
        from hippocampai.api.collaboration_routes import collab_manager

        return collab_manager.get_space(space_id)
    except Exception:  # noqa: BLE001
        logger.warning("Could not resolve collaboration space %s", space_id, exc_info=True)
        return None


def _space_owner_ids(space: Any) -> set[str]:
    ids = {str(space.owner_agent_id)}
    ids.update(str(item) for item in getattr(space, "collaborator_agent_ids", []) or [])
    return ids


async def _ensure_connection_active(sid: str) -> bool:
    """Revalidate the API key for active authenticated socket connections."""
    client_data = connected_clients.get(sid)
    if client_data is None:
        return False
    if not client_data.get("authenticated"):
        return True
    if _auth_service is None:
        await sio.emit("error", {"message": "Authentication service unavailable"}, room=sid)
        await sio.disconnect(sid)
        connected_clients.pop(sid, None)
        return False
    token = client_data.get("api_key")
    key_data = await _auth_service.validate_api_key(token) if token else None
    stored_key_id = client_data.get("api_key_id")
    if not key_data or (
        stored_key_id is not None and str(key_data.get("api_key_id")) != str(stored_key_id)
    ):
        await sio.emit("error", {"message": "API key revoked, expired, or invalid"}, room=sid)
        await sio.disconnect(sid)
        connected_clients.pop(sid, None)
        return False
    return True


async def disconnect_api_key_connections(api_key_id: Any) -> int:
    """Disconnect all active Socket.IO clients authenticated with an API key."""
    if api_key_id is None:
        return 0
    target = str(api_key_id)
    revoked = 0
    for sid, data in list(connected_clients.items()):
        if data.get("authenticated") and str(data.get("api_key_id")) == target:
            try:
                await sio.emit("error", {"message": "API key revoked or rotated"}, room=sid)
            except Exception:  # noqa: BLE001
                pass
            try:
                await sio.disconnect(sid)
            except Exception:  # noqa: BLE001
                pass
            connected_clients.pop(sid, None)
            revoked += 1
    return revoked


def configure_websocket_auth(auth_service: Any, user_auth_enabled: bool = True) -> None:
    """Configure the auth service and mode used to validate socket connections."""
    global _auth_service, _user_auth_enabled
    _auth_service = auth_service
    _user_auth_enabled = user_auth_enabled


def _auth_required() -> bool:
    """Return whether Socket.IO clients must authenticate with an API key."""
    if _user_auth_enabled is not None:
        return bool(_user_auth_enabled)
    return os.getenv("USER_AUTH_ENABLED", "false").lower() == "true"


def _extract_connect_token(
    auth: Optional[dict[str, Any]], environ: dict[str, Any]
) -> Optional[str]:
    """Extract an API key from Socket.IO auth data or the HTTP Authorization header."""
    if isinstance(auth, dict):
        token = auth.get("api_key") or auth.get("token")
        if isinstance(token, str) and token.strip():
            return token.strip()
    authorization = environ.get("HTTP_AUTHORIZATION") or environ.get("Authorization")
    if isinstance(authorization, str) and authorization.startswith("Bearer "):
        return authorization.removeprefix("Bearer ").strip() or None
    return None


# ============================================================================
# CONNECTION HANDLERS
# ============================================================================


@sio.event
async def connect(sid: str, environ: dict[str, Any], auth: Optional[dict[str, Any]] = None) -> None:
    """Handle client connection, validating API keys when auth is enabled."""
    auth_required = _auth_required()
    authenticated = False
    scopes: list[str] = []
    user_id: Optional[str] = None
    api_key: Optional[str] = None
    api_key_id: Optional[str] = None

    if auth_required:
        if _auth_service is None:
            raise socketio.exceptions.ConnectionRefusedError("Authentication service unavailable")
        token = _extract_connect_token(auth, environ)
        if not token:
            raise socketio.exceptions.ConnectionRefusedError("Authentication required")
        key_data = await _auth_service.validate_api_key(token)
        if not key_data:
            raise socketio.exceptions.ConnectionRefusedError("Invalid API key")
        scopes = list(key_data.get("scopes") or [])
        if SUBSCRIBE_SCOPE not in scopes:
            raise socketio.exceptions.ConnectionRefusedError("Insufficient API key scope")
        user_id = str(key_data["user_id"])
        api_key = token
        api_key_id = key_data.get("api_key_id")
        authenticated = True
    elif isinstance(auth, dict) and auth.get("user_id"):
        # Trusted local mode preserves the legacy client-provided user identity.
        user_id = str(auth["user_id"])

    logger.info(f"Client connected: {sid} (authenticated={authenticated})")

    connected_clients[sid] = {
        "user_id": user_id,
        "authenticated": authenticated,
        "scopes": scopes,
        "api_key": api_key,
        "api_key_id": api_key_id,
        "subscribed_user": None,
        "spaces": set(),
        "agents": set(),
        "connected_at": datetime.now(),
    }

    await sio.emit("connected", {"sid": sid, "timestamp": datetime.now().isoformat()}, room=sid)


@sio.event
async def disconnect(sid: str) -> None:
    """Handle client disconnection."""
    logger.info(f"Client disconnected: {sid}")
    if sid in connected_clients:
        del connected_clients[sid]


# ============================================================================
# SUBSCRIPTION HANDLERS
# ============================================================================


@sio.event
async def subscribe_user(sid: str, data: dict[str, Any]) -> None:
    """Subscribe to updates for a specific user."""
    client_data = connected_clients.get(sid)
    if client_data is None:
        await sio.emit("error", {"message": "Connection not initialized"}, room=sid)
        return
    if not await _ensure_connection_active(sid):
        return

    requested_user = data.get("user_id") if isinstance(data, dict) else None
    if client_data.get("authenticated"):
        actor = str(client_data.get("user_id"))
        if requested_user is not None and str(requested_user) != actor:
            await sio.emit("error", {"message": "Forbidden user subscription"}, room=sid)
            return
        user_id = actor
    else:
        if not requested_user:
            await sio.emit("error", {"message": "user_id required"}, room=sid)
            return
        user_id = str(requested_user)

    previous = client_data.get("subscribed_user")
    if previous and previous != user_id:
        await sio.leave_room(sid, f"user:{previous}")
    client_data["subscribed_user"] = user_id
    client_data["user_id"] = user_id
    await sio.enter_room(sid, f"user:{user_id}")
    logger.info(f"Client {sid} subscribed to user {user_id}")
    await sio.emit("subscribed", {"type": "user", "id": user_id}, room=sid)


@sio.event
async def subscribe_space(sid: str, data: dict[str, Any]) -> None:
    """Subscribe to updates for a specific collaboration space after membership checks."""
    space_id = data.get("space_id") if isinstance(data, dict) else None
    if not space_id:
        await sio.emit("error", {"message": "space_id required"}, room=sid)
        return
    client_data = connected_clients.get(sid)
    if client_data is None:
        await sio.emit("error", {"message": "Connection not initialized"}, room=sid)
        return
    if not await _ensure_connection_active(sid):
        return
    space = _lookup_space(str(space_id))
    if space is None or not getattr(space, "is_active", True):
        await sio.emit("error", {"message": "Forbidden space subscription"}, room=sid)
        return
    if client_data.get("authenticated"):
        actor = str(client_data.get("user_id"))
        allowed_ids = _space_owner_ids(space)
        allowed = actor in allowed_ids or any(
            _lookup_agent_owner(agent_id) == actor for agent_id in allowed_ids
        )
        if not allowed:
            await sio.emit("error", {"message": "Forbidden space subscription"}, room=sid)
            return

    connected_clients[sid]["spaces"].add(space_id)
    await sio.enter_room(sid, f"space:{space_id}")
    logger.info(f"Client {sid} subscribed to space {space_id}")
    await sio.emit("subscribed", {"type": "space", "id": space_id}, room=sid)


@sio.event
async def subscribe_agent(sid: str, data: dict[str, Any]) -> None:
    """Subscribe to updates for an owned agent only."""
    agent_id = data.get("agent_id") if isinstance(data, dict) else None
    if not agent_id:
        await sio.emit("error", {"message": "agent_id required"}, room=sid)
        return
    client_data = connected_clients.get(sid)
    if client_data is None:
        await sio.emit("error", {"message": "Connection not initialized"}, room=sid)
        return
    if not await _ensure_connection_active(sid):
        return
    owner_id = _lookup_agent_owner(str(agent_id))
    actor = client_data.get("user_id")
    if client_data.get("authenticated"):
        if owner_id is None or owner_id != str(actor):
            await sio.emit("error", {"message": "Forbidden agent subscription"}, room=sid)
            return
    elif owner_id is not None and actor is not None and owner_id != str(actor):
        await sio.emit("error", {"message": "Forbidden agent subscription"}, room=sid)
        return

    connected_clients[sid]["agents"].add(agent_id)
    await sio.enter_room(sid, f"agent:{agent_id}")
    logger.info(f"Client {sid} subscribed to agent {agent_id}")
    await sio.emit("subscribed", {"type": "agent", "id": agent_id}, room=sid)


@sio.event
async def unsubscribe(sid: str, data: dict[str, Any]) -> None:
    """Unsubscribe from a room."""
    sub_type = data.get("type")  # "user", "space", or "agent"
    sub_id = data.get("id")

    if not sub_type or not sub_id:
        await sio.emit("error", {"message": "type and id required"}, room=sid)
        return

    room = f"{sub_type}:{sub_id}"
    await sio.leave_room(sid, room)

    # Update client data
    if sid in connected_clients:
        if sub_type == "user":
            if connected_clients[sid].get("subscribed_user") == sub_id:
                connected_clients[sid]["subscribed_user"] = None
        elif sub_type == "space":
            connected_clients[sid]["spaces"].discard(sub_id)
        elif sub_type == "agent":
            connected_clients[sid]["agents"].discard(sub_id)

    logger.info(f"Client {sid} unsubscribed from {room}")
    await sio.emit("unsubscribed", {"type": sub_type, "id": sub_id}, room=sid)


# ============================================================================
# BROADCAST FUNCTIONS
# ============================================================================


async def broadcast_memory_created(user_id: str, memory: dict[str, Any]) -> None:
    """Broadcast when a new memory is created."""
    await sio.emit(
        "memory:created",
        {
            "memory": memory,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast memory:created to user:{user_id}")


async def broadcast_memory_updated(user_id: str, memory: dict[str, Any]) -> None:
    """Broadcast when a memory is updated."""
    await sio.emit(
        "memory:updated",
        {
            "memory": memory,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast memory:updated to user:{user_id}")


async def broadcast_memory_deleted(user_id: str, memory_id: str) -> None:
    """Broadcast when a memory is deleted."""
    await sio.emit(
        "memory:deleted",
        {
            "memory_id": memory_id,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast memory:deleted to user:{user_id}")


async def broadcast_collaboration_event(space_id: str, event: dict[str, Any]) -> None:
    """Broadcast collaboration events."""
    await sio.emit(
        "collaboration:event",
        {
            "event": event,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"space:{space_id}",
    )
    logger.debug(f"Broadcast collaboration:event to space:{space_id}")


async def broadcast_agent_notification(agent_id: str, notification: dict[str, Any]) -> None:
    """Broadcast notification to an agent."""
    await sio.emit(
        "agent:notification",
        {
            "notification": notification,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"agent:{agent_id}",
    )
    logger.debug(f"Broadcast agent:notification to agent:{agent_id}")


async def broadcast_health_alert(user_id: str, alert: dict[str, Any]) -> None:
    """Broadcast health alerts."""
    await sio.emit(
        "health:alert",
        {
            "alert": alert,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast health:alert to user:{user_id}")


async def broadcast_pattern_detected(user_id: str, pattern: dict[str, Any]) -> None:
    """Broadcast when a new pattern is detected."""
    await sio.emit(
        "prediction:pattern",
        {
            "pattern": pattern,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast prediction:pattern to user:{user_id}")


async def broadcast_anomaly_detected(user_id: str, anomaly: dict[str, Any]) -> None:
    """Broadcast when an anomaly is detected."""
    await sio.emit(
        "prediction:anomaly",
        {
            "anomaly": anomaly,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast prediction:anomaly to user:{user_id}")


async def broadcast_healing_action(user_id: str, action: dict[str, Any]) -> None:
    """Broadcast when a healing action is performed."""
    await sio.emit(
        "healing:action",
        {
            "action": action,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast healing:action to user:{user_id}")


async def broadcast_graph_updated(user_id: str, update_data: dict[str, Any]) -> None:
    """Broadcast when the knowledge graph is updated."""
    await sio.emit(
        "graph:updated",
        {
            "update": update_data,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast graph:updated to user:{user_id}")


async def broadcast_health_score_changed(user_id: str, old_score: float, new_score: float) -> None:
    """Broadcast when health score changes significantly."""
    await sio.emit(
        "health:score_changed",
        {
            "old_score": old_score,
            "new_score": new_score,
            "change": new_score - old_score,
            "timestamp": datetime.now().isoformat(),
        },
        room=f"user:{user_id}",
    )
    logger.debug(f"Broadcast health:score_changed to user:{user_id}")


# ============================================================================
# STATUS & DIAGNOSTICS
# ============================================================================


@sio.event
async def get_status(sid: str) -> None:
    """Get connection status and subscriptions."""
    if sid in connected_clients:
        client = connected_clients[sid]
        await sio.emit(
            "status",
            {
                "connected": True,
                "user_id": client["user_id"],
                "spaces": list(client["spaces"]),
                "agents": list(client["agents"]),
                "connected_at": client["connected_at"].isoformat(),
            },
            room=sid,
        )
    else:
        await sio.emit("status", {"connected": False}, room=sid)


@sio.event
async def ping(sid: str) -> None:
    """Ping-pong for connection health check."""
    await sio.emit("pong", {"timestamp": datetime.now().isoformat()}, room=sid)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def get_connected_clients_count() -> int:
    """Get the number of connected clients."""
    return len(connected_clients)


def get_user_connections(user_id: str) -> list[str]:
    """Get all connection IDs for a specific user."""
    return [sid for sid, client in connected_clients.items() if client.get("user_id") == user_id]


def get_space_connections(space_id: str) -> list[str]:
    """Get all connection IDs subscribed to a space."""
    return [
        sid for sid, client in connected_clients.items() if space_id in client.get("spaces", set())
    ]


def get_agent_connections(agent_id: str) -> list[str]:
    """Get all connection IDs subscribed to an agent."""
    return [
        sid for sid, client in connected_clients.items() if agent_id in client.get("agents", set())
    ]
