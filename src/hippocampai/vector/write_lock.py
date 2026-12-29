"""Mutual exclusion between all processes that share a Qdrant server.

``remember()`` looks for similar memories and then inserts. Two writers doing that at the
same time can both find nothing and both insert. The lock here makes the two steps one,
for writers on any machine, using nothing but the Qdrant server they already share.

Each lock is a point without vectors. Qdrant applies the updates to a point one after the
other and evaluates an update's filter as part of applying it, so "set the holder where
the holder is still X" succeeds for exactly one of several competing writers.

A holder keeps changing the point while it works. If the point stops changing for
``LEASE_SECONDS``, the holder has crashed and a waiting writer takes over. Waiting writers
measure that on their own clock, so clocks do not need to agree between machines.
"""

import asyncio
import logging
import random
import threading
import time
from typing import Any, Optional
from uuid import NAMESPACE_URL, uuid4, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    ReadConsistencyType,
    WriteOrdering,
)

logger = logging.getLogger(__name__)

LEASE_SECONDS = 30.0
HEARTBEAT_SECONDS = 5.0
ACQUIRE_TIMEOUT_SECONDS = 90.0
POLL_SECONDS = 0.05

# Older servers ignore update_filter, which makes creating a lock point racy
INSERT_ONLY_VERSION = (1, 16)

FREE = ""
LOCK_HOLDER_FIELD = "holder"
LOCK_BEAT_FIELD = "beat"


def ensure_lock_collection(client: QdrantClient, collection_name: str) -> None:
    """Create the lock collection and required payload indexes idempotently.

    Strict-mode Qdrant servers reject filtered ``set_payload`` updates unless
    the filtered fields are indexed. Concurrent initializers are safe: creating
    an existing collection is ignored and payload-index creation is verified
    against the collection schema when another writer wins the race.
    """
    exists = False
    try:
        exists = bool(client.collection_exists(collection_name))
    except Exception:  # noqa: BLE001 - older client/fallback to create attempt
        exists = False
    if not exists:
        try:
            client.create_collection(collection_name, vectors_config={})
        except Exception as exc:  # noqa: BLE001 - already exists / concurrent create
            exists = False
            try:
                exists = bool(client.collection_exists(collection_name))
            except Exception:  # noqa: BLE001
                exists = False
            if not exists:
                raise RuntimeError(
                    f"Could not create write-lock collection '{collection_name}': {exc}"
                ) from exc
    existing_fields: set[str] = set()
    try:
        info = client.get_collection(collection_name)
        schema = getattr(info, "payload_schema", None) or {}
        if hasattr(schema, "keys"):
            existing_fields = {str(name) for name in schema.keys()}
    except Exception:  # noqa: BLE001 - verify/retry via create_payload_index below
        existing_fields = set()
    for field_name, field_schema in (
        (LOCK_HOLDER_FIELD, PayloadSchemaType.KEYWORD),
        (LOCK_BEAT_FIELD, PayloadSchemaType.INTEGER),
    ):
        if field_name in existing_fields:
            continue
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                try:
                    client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field_name,
                        field_schema=field_schema,
                        wait=True,
                    )
                except TypeError:
                    client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field_name,
                        field_schema=field_schema,
                    )
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - concurrent init / already exists
                last_error = exc
                try:
                    info = client.get_collection(collection_name)
                    existing = getattr(info, "payload_schema", None) or {}
                    if field_name in existing:
                        last_error = None
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None:
            raise RuntimeError(
                f"Could not ensure write-lock payload index '{field_name}' on "
                f"'{collection_name}': {last_error}"
            ) from last_error


def validate_server_compatibility(client: QdrantClient) -> tuple[int, int]:
    """Validate that the Qdrant server supports atomic conditional updates."""
    cached = getattr(client, "_hippocampai_write_lock_version", None)
    if isinstance(cached, tuple) and len(cached) == 2:
        return cached
    try:
        raw_version = str(client.info().version)
    except Exception as exc:  # noqa: BLE001
        raise WriteLockError(
            "Could not determine Qdrant server version for distributed write-lock compatibility"
        ) from exc
    try:
        parts = raw_version.split(".")
        version = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError) as exc:
        raise WriteLockError(f"Unrecognized Qdrant server version '{raw_version}'") from exc
    if version < INSERT_ONLY_VERSION:
        raise WriteLockError(
            "Distributed write locks require Qdrant server 1.16 or newer "
            f"(found {raw_version})"
        )
    try:
        setattr(client, "_hippocampai_write_lock_version", version)
    except Exception:  # noqa: BLE001 - immutable/mock client
        pass
    return version


class WriteLockError(RuntimeError):
    """The write lock could not be acquired, or was lost."""


class WriteLock:
    """A lock on ``key``, held inside a ``with`` or ``async with`` block.

    Use an instance once. It is not reentrant.
    """

    def __init__(self, client: QdrantClient, collection_name: str, key: str) -> None:
        self._client = client
        self._collection = collection_name
        self._point_id = str(uuid5(NAMESPACE_URL, f"hippocampai:write-lock:{key}"))
        self._token = uuid4().hex
        self._released = threading.Event()
        self._heartbeat: Optional[threading.Thread] = None
        self._compat_validated = False

    def _validate_once(self) -> None:
        if not self._compat_validated:
            validate_server_compatibility(self._client)
            self._compat_validated = True

    def __enter__(self) -> "WriteLock":
        self._validate_once()
        self._start_waiting()
        while (delay := self._try_acquire()) is not None:
            time.sleep(delay)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    async def __aenter__(self) -> "WriteLock":
        # Sleeping is the only await, so a cancelled task cannot leave the lock held
        self._validate_once()
        self._start_waiting()
        while (delay := self._try_acquire()) is not None:
            await asyncio.sleep(delay)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.release()

    def _start_waiting(self) -> None:
        self._deadline = time.monotonic() + ACQUIRE_TIMEOUT_SECONDS
        self._seen: Optional[dict[str, Any]] = None
        self._seen_at = 0.0

    def _try_acquire(self) -> Optional[float]:
        """Try once to take the lock.

        Returns:
            None if the lock was taken, otherwise how many seconds to wait before trying again
        """
        state = self._read()
        now = time.monotonic()
        if state is None:
            return self._create()
        if state != self._seen:
            self._seen, self._seen_at = state, now
        abandoned = now - self._seen_at > LEASE_SECONDS
        if state["holder"] == FREE or abandoned:
            if state["holder"] != FREE:
                logger.warning("Taking over a write lock whose holder stopped responding")
            self._replace(state, {"holder": self._token, "beat": 0})
            if self._is_holder():
                self._heartbeat = threading.Thread(
                    target=self._keep_alive, name="hippocampai-write-lock", daemon=True
                )
                self._heartbeat.start()
                return None
        if now > self._deadline:
            raise WriteLockError("Timed out waiting for another writer to finish")
        return POLL_SECONDS * random.uniform(0.5, 1.5)

    def ensure_held(self) -> None:
        """Raise unless this writer still holds the lock.

        Call this right before writing. A process that was suspended for longer than the
        lease, such as on a sleeping laptop, may have lost the lock without noticing.
        """
        if not self._is_holder():
            raise WriteLockError("Lost the write lock before the memory was stored; try again")

    def release(self) -> None:
        """Give up the lock, if it is still held."""
        self._released.set()
        if self._heartbeat is not None:
            self._heartbeat.join()
            self._heartbeat = None
        try:
            self._replace({"holder": self._token}, {"holder": FREE})
        except Exception as e:
            # The write itself is done, and the lease frees the lock
            logger.warning(f"Could not release write lock, it will expire: {e}")

    def _keep_alive(self) -> None:
        beat = 0
        while not self._released.wait(HEARTBEAT_SECONDS):
            beat += 1
            try:
                self._replace({"holder": self._token}, {"beat": beat})
            except Exception as e:
                logger.warning(f"Write lock heartbeat failed: {e}")

    def _read(self) -> Optional[dict[str, Any]]:
        points = self._client.retrieve(
            collection_name=self._collection,
            ids=[self._point_id],
            with_payload=True,
            consistency=ReadConsistencyType.MAJORITY,
        )
        return points[0].payload if points else None

    def _is_holder(self) -> bool:
        state = self._read()
        return state is not None and state["holder"] == self._token

    def _replace(self, expected: dict[str, Any], new: dict[str, Any]) -> None:
        """Set ``new`` if the lock still has the ``expected`` values, atomically."""
        self._client.set_payload(
            collection_name=self._collection,
            payload=new,
            points=Filter(
                must=[
                    HasIdCondition(has_id=[self._point_id]),
                    *(
                        FieldCondition(key=key, match=MatchValue(value=value))
                        for key, value in expected.items()
                    ),
                ]
            ),
            wait=True,
            ordering=WriteOrdering.STRONG,
        )

    def _create(self) -> float:
        """Add the lock point, leaving it alone if another writer just did.

        Returns:
            How many seconds to wait before trying to take the lock
        """
        validate_server_compatibility(self._client)
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=self._point_id, vector={}, payload={"holder": FREE, "beat": 0})],
            # Matches no existing point, so this can insert but not overwrite
            update_filter=Filter(must=[HasIdCondition(has_id=[])]),
            wait=True,
            ordering=WriteOrdering.STRONG,
        )
        return 0.0

    def _server_supports_insert_only(self) -> bool:
        try:
            validate_server_compatibility(self._client)
            return True
        except WriteLockError:
            return False
