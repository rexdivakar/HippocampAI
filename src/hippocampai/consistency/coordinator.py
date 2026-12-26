"""Shared coordinator for durable mutations, tombstones and reconciliation."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from hippocampai.consistency.errors import TombstonedMemoryError
from hippocampai.consistency.store import (
    MutationRecord,
    MutationStore,
    OperationStatus,
    TombstoneRecord,
    request_hash,
)

logger = logging.getLogger(__name__)


class MemoryMutationCoordinator:
    """Coordinates SQLite outbox/tombstones with idempotent Qdrant mutations.

    Eventual consistency is explicit: vector writes/deletes are replayed from
    durable pending operations; no cross-database atomicity is claimed.
    """

    def __init__(self, store: MutationStore) -> None:
        self.store = store

    @property
    def enabled(self) -> bool:
        return True

    def ensure_not_tombstoned(self, memory_id: str) -> None:
        if self.store.is_tombstoned(memory_id):
            raise TombstonedMemoryError(f"Memory {memory_id} is durably deleted")

    def is_tombstoned(self, memory_id: str) -> bool:
        return self.store.is_tombstoned(memory_id)

    def begin(
        self,
        *,
        user_id: str,
        memory_id: str,
        operation: str,
        payload: dict[str, Any],
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
        request_digest: Optional[str] = None,
        tombstone_reason: Optional[str] = None,
        tombstone_metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[MutationRecord, bool]:
        return self.store.begin_operation(
            user_id=user_id,
            memory_id=memory_id,
            operation=operation,
            payload=payload,
            idempotency_key=idempotency_key,
            operation_id=operation_id,
            request_digest=request_digest,
            tombstone_reason=tombstone_reason,
            tombstone_metadata=tombstone_metadata,
        )

    def complete(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
    ) -> Optional[MutationRecord]:
        return self.store.complete_operation(operation_id, result, mark_version=mark_version)

    def fail(
        self, operation_id: str, error: str, *, retryable: bool = True
    ) -> Optional[MutationRecord]:
        return self.store.fail_operation(operation_id, error, retryable=retryable)

    def reconcile_pending(
        self,
        handler: Callable[[MutationRecord], Any],
        *,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Replay pending outbox operations; never resurrect tombstoned memories."""
        result: dict[str, Any] = {
            "enabled": True,
            "checked": 0,
            "completed": 0,
            "compensated": 0,
            "failed": 0,
            "errors": [],
        }
        for record in self.store.list_pending_operations(limit=limit):
            result["checked"] += 1
            if record.operation in {"create", "update"} and self.store.is_tombstoned(
                record.memory_id
            ):
                self.store.compensate_operation(record.operation_id)
                result["compensated"] += 1
                continue
            try:
                outcome = handler(record)
                result_value: Any = outcome
                mark_version: Optional[dict[str, Any]] = None
                if isinstance(outcome, dict) and "_mark_version" in outcome:
                    result_value = outcome.get("result")
                    mark_version = outcome.get("_mark_version")
                self.store.complete_operation(
                    record.operation_id,
                    result=result_value,
                    mark_version=mark_version,
                )
                result["completed"] += 1
            except Exception as exc:  # noqa: BLE001
                self.store.fail_operation(record.operation_id, str(exc), retryable=True)
                result["failed"] += 1
                result["errors"].append(
                    {
                        "operation_id": record.operation_id,
                        "memory_id": record.memory_id,
                        "operation": record.operation,
                        "error": type(exc).__name__,
                    }
                )
        return result

    def detect_orphans(
        self,
        qdrant: Any,
        *,
        user_id: Optional[str] = None,
        limit: int = 10000,
    ) -> list[dict[str, Any]]:
        """Find Qdrant records whose IDs have durable tombstones."""
        tombstones = self.store.get_tombstone_ids(user_id=user_id)
        if not tombstones:
            return []
        orphans: list[dict[str, Any]] = []
        filters = {"user_id": user_id} if user_id else {}
        for collection in (qdrant.collection_facts, qdrant.collection_prefs):
            try:
                results = qdrant.scroll(
                    collection_name=collection, filters=filters or None, limit=limit
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Orphan scan failed for %s: %s", collection, exc)
                continue
            for item in results:
                memory_id = str(item.get("id"))
                if memory_id in tombstones:
                    payload = item.get("payload") or {}
                    orphans.append(
                        {
                            "memory_id": memory_id,
                            "user_id": payload.get("user_id"),
                            "collection": collection,
                        }
                    )
        return orphans

    def purge_orphans(
        self,
        qdrant: Any,
        *,
        user_id: Optional[str] = None,
        limit: int = 10000,
    ) -> dict[str, Any]:
        """Delete tombstoned Qdrant records; safe to repeat after crashes."""
        orphans = self.detect_orphans(qdrant, user_id=user_id, limit=limit)
        by_collection: dict[str, list[str]] = {}
        for orphan in orphans:
            by_collection.setdefault(orphan["collection"], []).append(orphan["memory_id"])
        deleted = 0
        for collection, ids in by_collection.items():
            qdrant.delete(collection_name=collection, ids=ids)
            deleted += len(ids)
        return {
            "orphans_found": len(orphans),
            "orphans_deleted": deleted,
            "collections": sorted(by_collection),
        }

    def status(self) -> dict[str, Any]:
        return self.store.stats()

    def tombstone(
        self, memory_id: str, user_id: str, reason: str = "deleted", **kwargs: Any
    ) -> TombstoneRecord:
        return self.store.add_tombstone(memory_id, user_id, reason, **kwargs)

    def get_tombstone(self, memory_id: str) -> Optional[TombstoneRecord]:
        return self.store.get_tombstone(memory_id)

    def list_tombstones(
        self,
        user_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return [
            item.to_dict()
            for item in self.store.list_tombstones(user_id, limit=limit, offset=offset)
        ]

    def list_operations(
        self,
        *,
        status: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return [
            record.to_dict()
            for record in self.store.list_operations(
                status=status,
                user_id=user_id,
                memory_id=memory_id,
                limit=limit,
                offset=offset,
            )
        ]


__all__ = [
    "MemoryMutationCoordinator",
    "MutationRecord",
    "MutationStore",
    "OperationStatus",
    "TombstoneRecord",
    "request_hash",
]
