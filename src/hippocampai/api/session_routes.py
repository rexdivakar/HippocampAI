"""API routes for session and user management."""

import logging
import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from hippocampai.api.middleware import is_admin_request, require_admin
from hippocampai.api.tenant_scope import authenticated_owner, require_owner

# Marks memories a session soft delete hid, so a restore brings back only those.
from hippocampai.client import SESSION_SOFT_DELETE_MARK
from hippocampai.storage import get_user_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


# ============================================
# REQUEST/RESPONSE MODELS
# ============================================


class SoftDeleteRequest(BaseModel):
    """Request to soft delete a session."""

    session_id: str
    reason: Optional[str] = None
    admin_user_id: str  # Who is performing the delete


class WipeUserDataRequest(BaseModel):
    """Request to wipe all user data."""

    user_id: str
    reason: Optional[str] = None
    admin_user_id: str
    confirm: bool = False  # Must be True to proceed


class RestoreSessionRequest(BaseModel):
    """Request to restore a soft-deleted session."""

    record_id: str
    admin_user_id: str


class SessionResponse(BaseModel):
    """Session response."""

    session_id: str
    user_id: str
    created_at: datetime
    last_active_at: datetime
    is_active: bool
    is_deleted: bool
    memory_count: int


class SoftDeleteResponse(BaseModel):
    """Soft delete record response."""

    id: str
    entity_type: str
    entity_id: str
    user_id: str
    session_id: Optional[str]
    deleted_at: datetime
    deleted_by: str
    reason: Optional[str]
    is_restored: bool


# ============================================
# ENDPOINTS
# ============================================


def _acting_admin_id(request: Request, supplied: str) -> str:
    """Use the authenticated admin principal for audit fields when present."""
    actor = getattr(request.state, "user_id", None)
    return str(actor) if actor is not None else supplied


@router.get("/list")
async def list_sessions(
    request: Request,
    user_id: str = Query(..., description="User ID to list sessions for"),
    include_deleted: bool = Query(False, description="Include soft-deleted sessions (admin only)"),
    limit: Annotated[Optional[int], Query(ge=1, le=1000)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[SessionResponse]:
    """List all sessions for a user."""
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        require_owner(actor, user_id)
    if include_deleted and not await is_admin_request(request):
        raise HTTPException(status_code=403, detail="Admin access required")
    store = get_user_store()
    sessions = store.get_user_sessions(user_id, include_deleted=include_deleted)
    sessions = sessions[offset : offset + limit] if limit is not None else sessions[offset:]

    return [
        SessionResponse(
            session_id=s.session_id,
            user_id=s.user_id,
            created_at=s.created_at,
            last_active_at=s.last_active_at,
            is_active=s.is_active,
            is_deleted=s.is_deleted,
            memory_count=s.memory_count,
        )
        for s in sessions
    ]


@router.get("/stats", dependencies=[Depends(require_admin)])
async def get_session_stats() -> dict:
    """Get session storage statistics."""
    try:
        store = get_user_store()
        return store.get_stats()
    except Exception as e:
        logger.warning(f"Could not get session stats: {e}")
        return {"total_users": 0, "total_sessions": 0, "deleted_sessions": 0, "total_memories": 0}


@router.get("/{session_id}")
async def get_session(
    request: Request,
    session_id: str,
    include_deleted: bool = Query(False, description="Include if soft-deleted (admin only)"),
) -> SessionResponse:
    """Get a specific session."""
    store = get_user_store()
    session = store.get_session(session_id, include_deleted=include_deleted)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    actor = authenticated_owner(request, write=False)
    if actor is not None:
        is_admin = await is_admin_request(request)
        if include_deleted and not is_admin:
            raise HTTPException(status_code=403, detail="Admin access required")
        if session.user_id != actor and not is_admin:
            raise HTTPException(status_code=404, detail="Session not found")

    return SessionResponse(
        session_id=session.session_id,
        user_id=session.user_id,
        created_at=session.created_at,
        last_active_at=session.last_active_at,
        is_active=session.is_active,
        is_deleted=session.is_deleted,
        memory_count=session.memory_count,
    )


@router.post("/soft-delete", dependencies=[Depends(require_admin)])
async def soft_delete_session(request: Request, payload: SoftDeleteRequest) -> SoftDeleteResponse:
    """
    Soft delete a session.

    This marks the session as deleted but preserves the data.
    Memories will no longer be visible to agents or dashboard.
    Admins can still view and restore the data.
    """
    store = get_user_store()
    deleted_by = _acting_admin_id(request, payload.admin_user_id)

    try:
        session = store.get_session(payload.session_id, include_deleted=True)
        if session is None:
            raise ValueError(f"Session {payload.session_id} not found")
        if session.is_deleted:
            # A second record would let an old restore undo this deletion.
            raise HTTPException(status_code=409, detail="Session is already deleted")

        # Also soft-delete this user's memories in Qdrant. Session ids are
        # chosen by clients ("default", "chat-1"), so match on the owner too.
        await _soft_delete_qdrant_memories(payload.session_id, session.user_id)

        record = store.soft_delete_session(
            session_id=payload.session_id, deleted_by=deleted_by, reason=payload.reason
        )

        logger.info(f"Soft deleted session {payload.session_id} by {deleted_by}")

        return SoftDeleteResponse(
            id=record.id,
            entity_type=record.entity_type,
            entity_id=record.entity_id,
            user_id=record.user_id,
            session_id=record.session_id,
            deleted_at=record.deleted_at,
            deleted_by=record.deleted_by,
            reason=record.reason,
            is_restored=record.is_restored,
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception(f"Failed to soft delete session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/wipe-user-data", dependencies=[Depends(require_admin)])
async def wipe_user_data(request: Request, payload: WipeUserDataRequest) -> dict:
    """
    Soft delete ALL data for a user.

    This is a destructive operation that marks all sessions and memories as deleted.
    Requires confirmation flag to be True.
    """
    if not payload.confirm:
        raise HTTPException(
            status_code=400,
            detail="Must set confirm=true to wipe user data. This action cannot be easily undone.",
        )

    store = get_user_store()
    deleted_by = _acting_admin_id(request, payload.admin_user_id)

    try:
        # Get all sessions first
        sessions = store.get_user_sessions(payload.user_id, include_deleted=False)

        # Soft delete memories in Qdrant for each session
        for session in sessions:
            await _soft_delete_qdrant_memories(session.session_id, payload.user_id)

        # Soft delete all sessions in DuckDB
        records = store.soft_delete_user_data(
            user_id=payload.user_id, deleted_by=deleted_by, reason=payload.reason
        )

        logger.warning(f"Wiped all data for user {payload.user_id} by {deleted_by}")

        return {
            "success": True,
            "user_id": payload.user_id,
            "sessions_deleted": len(records),
            "deleted_by": deleted_by,
            "reason": payload.reason,
            "message": f"Successfully soft-deleted {len(records)} sessions. Data can be restored by admin.",
        }
    except Exception as e:
        logger.exception(f"Failed to wipe user data: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/deleted/list", dependencies=[Depends(require_admin)])
async def list_soft_deletes(
    user_id: Optional[str] = Query(None, description="Filter by user ID"),
    include_restored: bool = Query(False, description="Include restored records"),
    limit: int = Query(100, ge=1, le=500),
) -> list[SoftDeleteResponse]:
    """List soft-deleted records (admin only)."""
    store = get_user_store()
    records = store.get_soft_deletes(
        user_id=user_id, include_restored=include_restored, limit=limit
    )

    return [
        SoftDeleteResponse(
            id=r.id,
            entity_type=r.entity_type,
            entity_id=r.entity_id,
            user_id=r.user_id,
            session_id=r.session_id,
            deleted_at=r.deleted_at,
            deleted_by=r.deleted_by,
            reason=r.reason,
            is_restored=r.is_restored,
        )
        for r in records
    ]


@router.post("/restore", dependencies=[Depends(require_admin)])
async def restore_session(request: Request, payload: RestoreSessionRequest) -> SessionResponse:
    """
    Restore a soft-deleted session (admin only).

    This will make the session and its memories visible again.
    """
    store = get_user_store()
    restored_by = _acting_admin_id(request, payload.admin_user_id)

    try:
        # Get the soft delete record first
        records = store.get_soft_deletes(include_restored=False)
        record = next((r for r in records if r.id == payload.record_id), None)

        if not record:
            raise HTTPException(status_code=404, detail="Soft delete record not found")

        if not record.session_id:
            raise HTTPException(status_code=400, detail="Record has no session_id")

        # Only the newest open deletion of a session can be restored; an older
        # one would bring back memories a later deletion hid.
        newer = [
            r
            for r in records
            if r.id != record.id
            and r.session_id == record.session_id
            and r.user_id == record.user_id
            and r.deleted_at > record.deleted_at
        ]
        if newer:
            raise HTTPException(
                status_code=409,
                detail="A newer deletion of this session exists; restore that record instead",
            )

        # Restore memories in Qdrant
        await _restore_qdrant_memories(
            record.session_id, record.user_id, deleted_at=_parse_timestamp(record.deleted_at)
        )

        # Restore session in DuckDB
        session = store.restore_session(payload.record_id, restored_by)

        logger.info(f"Restored session {session.session_id} by {restored_by}")

        return SessionResponse(
            session_id=session.session_id,
            user_id=session.user_id,
            created_at=session.created_at,
            last_active_at=session.last_active_at,
            is_active=session.is_active,
            is_deleted=session.is_deleted,
            memory_count=session.memory_count,
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Failed to restore session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/sync-from-qdrant", dependencies=[Depends(require_admin)])
async def sync_from_qdrant() -> dict:
    """Sync sessions from Qdrant to DuckDB (admin only)."""
    from qdrant_client import QdrantClient

    from hippocampai.storage.models import Session, User

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    store = get_user_store()

    collections = ["hippocampai_facts", "hippocampai_prefs", "personal_facts"]
    users_created = 0
    sessions_created = 0
    users_seen = set()
    sessions_seen = set()

    for collection in collections:
        try:
            if not client.collection_exists(collection):
                continue

            offset = None
            while True:
                results, offset = client.scroll(
                    collection_name=collection,
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                )

                if not results:
                    break

                for point in results:
                    payload = point.payload or {}
                    user_id = payload.get("user_id")
                    session_id = payload.get("session_id")

                    if user_id and user_id not in users_seen:
                        users_seen.add(user_id)
                        try:
                            existing = store.get_user(user_id, include_deleted=True)
                            if not existing:
                                from datetime import datetime

                                created_str = payload.get(
                                    "created_at", datetime.utcnow().isoformat()
                                )
                                if isinstance(created_str, str):
                                    created_str = created_str.replace("Z", "+00:00")
                                    created_at = datetime.fromisoformat(created_str)
                                else:
                                    created_at = created_str
                                user = User(
                                    user_id=user_id,
                                    username=payload.get("metadata", {}).get("username"),
                                    created_at=created_at,
                                )
                                store.create_user(user)
                                users_created += 1
                        except Exception as e:
                            logger.debug(f"Could not create user {user_id}: {e}")

                    if session_id and session_id not in sessions_seen:
                        sessions_seen.add(session_id)
                        try:
                            existing = store.get_session(session_id, include_deleted=True)
                            if not existing:
                                from datetime import datetime

                                created_str = payload.get(
                                    "created_at", datetime.utcnow().isoformat()
                                )
                                if isinstance(created_str, str):
                                    created_str = created_str.replace("Z", "+00:00")
                                    created_at = datetime.fromisoformat(created_str)
                                else:
                                    created_at = created_str
                                session = Session(
                                    session_id=session_id,
                                    user_id=user_id or "unknown",
                                    created_at=created_at,
                                    memory_count=1,
                                )
                                store.create_session(session)
                                sessions_created += 1
                            else:
                                store.update_session_memory_count(
                                    session_id, existing.memory_count + 1
                                )
                        except Exception as e:
                            logger.debug(f"Could not process session {session_id}: {e}")

                if offset is None:
                    break
        except Exception as e:
            logger.warning(f"Error scanning {collection}: {e}")

    return {
        "success": True,
        "users_created": users_created,
        "sessions_created": sessions_created,
        "total_users_seen": len(users_seen),
        "total_sessions_seen": len(sessions_seen),
    }


# ============================================
# QDRANT SOFT DELETE HELPERS
# ============================================


_QDRANT_COLLECTIONS = ["hippocampai_facts", "hippocampai_prefs", "personal_facts"]
_SCROLL_PAGE = 1000
# How far apart a legacy point's deleted_at and its soft-delete record can be.
_LEGACY_RESTORE_WINDOW = timedelta(minutes=5)


def _qdrant_client() -> Any:
    from qdrant_client import QdrantClient

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=qdrant_url, api_key=qdrant_api_key)


def _session_pages(
    client: Any, collection: str, session_id: str, user_id: str
) -> Iterator[list[Any]]:
    """One user's session points, a scroll page at a time.

    Pages are handled one by one so a large session never has to fit in memory
    or in a single Qdrant request.
    """
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    session_filter = Filter(
        must=[
            FieldCondition(key="session_id", match=MatchValue(value=session_id)),
            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        ]
    )
    offset = None
    while True:
        page, offset = client.scroll(
            collection_name=collection,
            scroll_filter=session_filter,
            limit=_SCROLL_PAGE,
            offset=offset,
            with_payload=True,
        )
        if page:
            yield list(page)
        if offset is None or not page:
            return


def _parse_timestamp(value: Any) -> Optional[datetime]:
    """A stored timestamp as a naive UTC datetime, or None if it can't be read."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


async def _soft_delete_qdrant_memories(
    session_id: str, user_id: str, client: Optional[Any] = None
) -> int:
    """Hide one user's session memories in Qdrant by setting is_deleted.

    Memories that are already deleted are left alone, so a later restore
    doesn't bring back a memory the user deleted on their own. A failure is
    raised, so the caller doesn't mark the session deleted while its memories
    are still visible.
    """
    from qdrant_client.models import PointIdsList

    client = client or _qdrant_client()
    total_updated = 0
    deleted_at = datetime.utcnow().isoformat()

    for collection in _QDRANT_COLLECTIONS:
        if not client.collection_exists(collection):
            continue
        for page in _session_pages(client, collection, session_id, user_id):
            point_ids = [p.id for p in page if not (p.payload or {}).get("is_deleted")]
            if not point_ids:
                continue
            client.set_payload(
                collection_name=collection,
                payload={
                    "is_deleted": True,
                    "deleted_at": deleted_at,
                    SESSION_SOFT_DELETE_MARK: True,
                },
                points=PointIdsList(points=point_ids),
            )
            total_updated += len(point_ids)
        logger.info(f"Soft deleted {total_updated} memories so far (up to {collection})")

    return total_updated


async def _restore_qdrant_memories(
    session_id: str,
    user_id: str,
    client: Optional[Any] = None,
    deleted_at: Optional[datetime] = None,
) -> int:
    """Bring back the memories a session soft delete hid for one user.

    Only points with the session soft-delete mark are restored. Points hidden
    before the mark existed are recognised by the ``deleted_at`` this route
    wrote; when the deletion time of the record being restored is given, only
    those written within ``_LEGACY_RESTORE_WINDOW`` of it count. A memory
    deleted on its own has ``is_deleted`` but no mark and no ``deleted_at``, and
    stays deleted. A failure is raised, so the caller doesn't mark the session
    restored while its memories are still hidden.
    """
    from qdrant_client.models import PointIdsList

    client = client or _qdrant_client()
    total_updated = 0

    def hidden_by_session(payload: dict[str, Any]) -> bool:
        if not payload.get("is_deleted"):
            return False
        mark = payload.get(SESSION_SOFT_DELETE_MARK)
        if mark is not None:
            return mark is True
        point_deleted_at = _parse_timestamp(payload.get("deleted_at"))
        if point_deleted_at is None:
            return False
        if deleted_at is None:
            return True
        return abs(point_deleted_at - deleted_at) <= _LEGACY_RESTORE_WINDOW

    for collection in _QDRANT_COLLECTIONS:
        if not client.collection_exists(collection):
            continue
        for page in _session_pages(client, collection, session_id, user_id):
            point_ids = [p.id for p in page if hidden_by_session(p.payload or {})]
            if not point_ids:
                continue
            client.set_payload(
                collection_name=collection,
                payload={
                    "is_deleted": False,
                    "deleted_at": None,
                    SESSION_SOFT_DELETE_MARK: False,
                },
                points=PointIdsList(points=point_ids),
            )
            total_updated += len(point_ids)
        logger.info(f"Restored {total_updated} memories so far (up to {collection})")

    return total_updated
