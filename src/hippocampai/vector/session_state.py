"""Which sessions are in the middle of (or under) an admin soft delete.

A session soft delete hides a user's session memories page by page. A memory
written into that session while the delete runs, or after it, would stay
visible, so the delete records here that the session is deleted, and
``remember()`` checks it while holding the same per-user write lock the delete
holds. The record is one point without vectors per (user, session), in a small
collection next to the memory collections, so every process sharing the Qdrant
server sees it.
"""

import logging
from typing import Any, Optional
from uuid import NAMESPACE_URL, uuid5

logger = logging.getLogger(__name__)

SESSION_STATE_SUFFIX = "_session_state"
DELETION_FIELD = "deletion_id"


class SessionDeletedError(ValueError):
    """The session a memory is written to has been soft-deleted."""


def session_state_collection(collection_facts: str) -> str:
    return f"{collection_facts}{SESSION_STATE_SUFFIX}"


def _point_id(user_id: str, session_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"hippocampai:session-state:{user_id}:{session_id}"))


def ensure_session_state_collection(client: Any, collection_name: str) -> None:
    if client.collection_exists(collection_name):
        return
    try:
        client.create_collection(collection_name, vectors_config={})
    except Exception:  # noqa: BLE001 - another writer created it first
        if not client.collection_exists(collection_name):
            raise


def active_deletion(
    client: Any, collection_name: str, user_id: str, session_id: str
) -> Optional[str]:
    """The id of the deletion that covers this session now, or None."""
    if client.collection_exists(collection_name) is not True:
        return None
    points = client.retrieve(
        collection_name=collection_name,
        ids=[_point_id(user_id, session_id)],
        with_payload=True,
    )
    if not isinstance(points, list) or not points:
        return None
    payload = points[0].payload
    value = payload.get(DELETION_FIELD) if isinstance(payload, dict) else None
    # Only a real id counts, so a stand-in client never blocks writes by accident.
    return value if isinstance(value, str) and value else None


def mark_session_deleted(
    client: Any, collection_name: str, user_id: str, session_id: str, deletion_id: str
) -> None:
    """Record that ``deletion_id`` covers this session. Call with the owner's lock held."""
    from qdrant_client.models import PointStruct

    ensure_session_state_collection(client, collection_name)
    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=_point_id(user_id, session_id),
                vector={},
                payload={
                    "user_id": user_id,
                    "session_id": session_id,
                    DELETION_FIELD: deletion_id,
                },
            )
        ],
        wait=True,
    )


def clear_session_deletion(
    client: Any, collection_name: str, user_id: str, session_id: str, deletion_id: str
) -> bool:
    """Lift ``deletion_id`` from the session, unless a different deletion covers it now.

    Call with the owner's lock held. Returns whether the record was cleared.
    """
    current = active_deletion(client, collection_name, user_id, session_id)
    if current is None:
        return False
    if current != deletion_id:
        logger.warning(
            "Not clearing the deletion of session %s: a newer deletion covers it", session_id
        )
        return False
    client.set_payload(
        collection_name=collection_name,
        payload={DELETION_FIELD: None},
        points=[_point_id(user_id, session_id)],
        wait=True,
    )
    return True


def ensure_session_writable(
    client: Any, collection_name: str, user_id: str, session_id: Optional[str]
) -> None:
    """Refuse a write into a soft-deleted session. Call with the owner's lock held."""
    if not session_id:
        return
    deletion_id = active_deletion(client, collection_name, user_id, session_id)
    if deletion_id is not None:
        raise SessionDeletedError(
            f"Session {session_id} is soft-deleted; restore it before adding memories"
        )
