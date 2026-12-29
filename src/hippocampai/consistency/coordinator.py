"""Shared coordinator for durable mutations, tombstones and reconciliation."""

from __future__ import annotations

import logging
import os
import socket
import uuid
from typing import Any, Callable, Optional

from hippocampai.consistency.control_store import ControlStore
from hippocampai.consistency.errors import (
    OperationLeaseError,
    StaleOperationError,
    TombstonedMemoryError,
)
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
        self.control_store = ControlStore.for_store(store)
        # Bootstrap pre-existing metadata tombstones into the independent
        # durable ledger and replay any ledger-only deletions after restore.
        try:
            self.control_store.sync_from_store(store)
            self.control_store.merge_into_store(store)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Deletion ledger bootstrap failed (fail-visible): %s", exc)

    @property
    def enabled(self) -> bool:
        return True

    def _ensure_writes_allowed(self) -> None:
        self.control_store.ensure_writes_allowed()

    def _record_deletion(
        self,
        *,
        memory_id: str,
        user_id: str,
        reason: str,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        deleted_at: Optional[Any] = None,
    ) -> None:
        # A durable tombstone must also be present in the independent ledger
        # that survives metadata restores; propagate ledger failures instead of
        # silently accepting a deletion that backups could resurrect.
        self.control_store.record_deletion(
            memory_id,
            user_id,
            reason,
            operation_id=operation_id,
            metadata=metadata,
            deleted_at=deleted_at,
        )

    def ensure_not_tombstoned(self, memory_id: str) -> None:
        if self.store.is_tombstoned(memory_id) or self.control_store.is_deleted(memory_id):
            raise TombstonedMemoryError(f"Memory {memory_id} is durably deleted")

    def is_tombstoned(self, memory_id: str) -> bool:
        return self.store.is_tombstoned(memory_id) or self.control_store.is_deleted(memory_id)

    @staticmethod
    def _new_owner() -> str:
        return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"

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
        expected_version: Optional[int] = None,
        claim_owner: Optional[str] = None,
        lease_seconds: Optional[float] = None,
        batch_id: Optional[str] = None,
    ) -> tuple[MutationRecord, bool]:
        self._ensure_writes_allowed()
        record, created = self.store.begin_operation(
            user_id=user_id,
            memory_id=memory_id,
            operation=operation,
            payload=payload,
            idempotency_key=idempotency_key,
            operation_id=operation_id,
            request_digest=request_digest,
            tombstone_reason=tombstone_reason,
            tombstone_metadata=tombstone_metadata,
            expected_version=expected_version,
            claim_owner=claim_owner,
            lease_seconds=lease_seconds,
            batch_id=batch_id,
        )
        if tombstone_reason is not None:
            self._record_deletion(
                memory_id=str(memory_id),
                user_id=str(user_id),
                reason=str(tombstone_reason),
                operation_id=record.operation_id,
                metadata=tombstone_metadata or {},
                deleted_at=record.created_at,
            )
        return record, created

    def begin_create_many(
        self, requests: list[dict[str, Any]]
    ) -> list[MutationRecord]:
        """Reserve create operations in one batch when the store supports it."""
        self._ensure_writes_allowed()
        memory_ids = [str(request["memory_id"]) for request in requests if request]
        tombstone_lookup = getattr(self.store, "get_tombstoned_ids_among", None)
        if memory_ids and callable(tombstone_lookup):
            tombstoned = tombstone_lookup(memory_ids)
            if tombstoned:
                first = next(
                    memory_id for memory_id in memory_ids if memory_id in tombstoned
                )
                raise TombstonedMemoryError(f"Memory {first} is durably deleted")
        batch_fn = getattr(self.store, "begin_create_operations_batch", None)
        if (
            getattr(self.store, "batch_mutations_supported", False)
            and callable(batch_fn)
        ):
            return list(batch_fn(requests))
        records: list[MutationRecord] = []
        try:
            for request in requests:
                record, _created = self.begin(
                    user_id=str(request["user_id"]),
                    memory_id=str(request["memory_id"]),
                    operation="create",
                    payload=request["payload"],
                    request_digest=request.get("request_digest"),
                    claim_owner=request.get("claim_owner"),
                    lease_seconds=request.get("lease_seconds"),
                    batch_id=request.get("batch_id"),
                )
                records.append(record)
        except Exception:
            # Non-batch/Postgres fallback: no Qdrant write occurred; compensate
            # any reservations created earlier in this batch so reconciliation
            # never replays a partially reserved request set.
            for record in records:
                try:
                    self.store.compensate_operation(
                        record.operation_id, reason="batch_begin_failed_before_write"
                    )
                except Exception:  # noqa: BLE001 - best effort cleanup; lease expiry remains
                    logger.warning(
                        "Could not compensate partially reserved batch operation %s",
                        record.operation_id,
                    )
            raise
        return records

    def complete_many(
        self, completions: list[dict[str, Any]]
    ) -> list[Optional[MutationRecord]]:
        """Complete many leased operations in one batch when supported."""
        self._ensure_writes_allowed()
        batch_fn = getattr(self.store, "complete_operations_batch", None)
        if (
            getattr(self.store, "batch_mutations_supported", False)
            and callable(batch_fn)
        ):
            return list(batch_fn(completions))
        return [
            self.complete(
                str(completion["operation_id"]),
                result=completion.get("result"),
                mark_version=completion.get("mark_version"),
                fencing_token=completion.get("fencing_token"),
                owner=completion.get("owner"),
            )
            for completion in completions
        ]

    def claim(
        self,
        operation_id: str,
        *,
        owner: Optional[str] = None,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        self._ensure_writes_allowed()
        return self.store.claim_operation(
            operation_id, owner or self._new_owner(), lease_seconds=lease_seconds
        )

    def renew(
        self,
        operation_id: str,
        *,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        self._ensure_writes_allowed()
        return self.store.renew_lease(
            operation_id, owner, fencing_token, lease_seconds=lease_seconds
        )

    def complete(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        self._ensure_writes_allowed()
        return self.store.complete_operation(
            operation_id,
            result,
            mark_version=mark_version,
            fencing_token=fencing_token,
            owner=owner,
        )

    def fail(
        self,
        operation_id: str,
        error: str,
        *,
        retryable: bool = True,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        self._ensure_writes_allowed()
        return self.store.fail_operation(
            operation_id,
            error,
            retryable=retryable,
            fencing_token=fencing_token,
            owner=owner,
        )

    def reconcile_pending(
        self,
        handler: Callable[[MutationRecord], Any],
        *,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Replay pending outbox operations; never resurrect tombstoned memories."""
        self._ensure_writes_allowed()
        result: dict[str, Any] = {
            "enabled": True,
            "checked": 0,
            "completed": 0,
            "compensated": 0,
            "failed": 0,
            "stale": 0,
            "lease_conflicts": 0,
            "errors": [],
        }
        owner = self._new_owner()
        for record in self.store.list_pending_operations(limit=limit):
            result["checked"] += 1
            if record.operation in {"create", "update"} and self.store.is_tombstoned(
                record.memory_id
            ):
                self.store.compensate_operation(record.operation_id)
                result["compensated"] += 1
                continue
            try:
                claimed = self.store.claim_operation(
                    record.operation_id, owner=f"{owner}:{record.operation_id}", lease_seconds=60.0
                )
            except OperationLeaseError:
                result["lease_conflicts"] += 1
                continue
            except StaleOperationError:
                result["stale"] += 1
                continue
            if claimed is None:
                result["stale"] += 1
                continue
            try:
                outcome = handler(claimed)
                result_value: Any = outcome
                mark_version: Optional[dict[str, Any]] = None
                if isinstance(outcome, dict) and "_mark_version" in outcome:
                    result_value = outcome.get("result")
                    mark_version = outcome.get("_mark_version")
                self.store.complete_operation(
                    claimed.operation_id,
                    result=result_value,
                    mark_version=mark_version,
                    fencing_token=claimed.fencing_token,
                    owner=claimed.lease_owner,
                )
                result["completed"] += 1
            except StaleOperationError:
                result["stale"] += 1
            except Exception as exc:  # noqa: BLE001
                try:
                    self.store.fail_operation(
                        claimed.operation_id,
                        str(exc),
                        retryable=True,
                        fencing_token=claimed.fencing_token,
                        owner=claimed.lease_owner,
                    )
                except StaleOperationError:
                    result["stale"] += 1
                    continue
                result["failed"] += 1
                result["errors"].append(
                    {
                        "operation_id": claimed.operation_id,
                        "memory_id": claimed.memory_id,
                        "operation": claimed.operation,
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
        page_size = max(1, min(int(limit or 1000), 1000))
        for collection in (qdrant.collection_facts, qdrant.collection_prefs):
            try:
                scroll_all = getattr(qdrant, "scroll_all", None)
                if callable(scroll_all):
                    # Complete paginated scan: do not silently truncate at one page.
                    results = scroll_all(
                        collection_name=collection,
                        filters=filters or None,
                        page_size=page_size,
                    )
                else:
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

    def restore_latest_committed(self, memory_id: str) -> Optional[Any]:
        """Return the last durably committed snapshot for *memory_id*, if any."""
        return self.store.get_committed_result(memory_id)

    def status(self) -> dict[str, Any]:
        return self.store.stats()

    def tombstone(
        self, memory_id: str, user_id: str, reason: str = "deleted", **kwargs: Any
    ) -> TombstoneRecord:
        self._ensure_writes_allowed()
        record = self.store.add_tombstone(memory_id, user_id, reason, **kwargs)
        metadata = kwargs.get("metadata")
        self._record_deletion(
            memory_id=str(memory_id),
            user_id=str(user_id),
            reason=str(reason),
            operation_id=record.operation_id,
            metadata=metadata if isinstance(metadata, dict) else {},
            deleted_at=record.deleted_at,
        )
        return record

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
