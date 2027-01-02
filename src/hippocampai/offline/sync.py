"""Sync manager for offline operations."""

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterator, Optional

from hippocampai.offline.queue import (
    OfflineQueue,
    OperationType,
    QueuedOperation,
    StaleClaimError,
)

if TYPE_CHECKING:
    from hippocampai.client import MemoryClient

logger = logging.getLogger(__name__)

# Optional remember() arguments that a queued operation may carry. They are
# replayed as given so a memory stored offline ends up the same as one stored
# online (same expiry, agent, run and visibility).
_REMEMBER_OPTIONAL_ARGS = (
    "ttl_days",
    "agent_id",
    "run_id",
    "visibility",
    "auto_resolve_conflicts",
    "resolution_strategy",
)

# Returned by _execute_operation when a queued remember must not be stored:
# its time to live ran out while it was queued, or the memory it made was
# removed after a replay that was interrupted.
_NOT_STORED = object()


@dataclass
class SyncStats:
    """Statistics from sync operation."""

    total_operations: int = 0
    successful: int = 0
    failed: int = 0
    retried: int = 0
    skipped: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


class SyncManager:
    """Manages syncing offline operations to backend.

    Example:
        >>> sync_manager = SyncManager(client, queue)
        >>> stats = sync_manager.sync()
        >>> print(f"Synced {stats.successful} operations")
    """

    def __init__(self, client: "MemoryClient", queue: OfflineQueue, lease_seconds: float = 300.0):
        self.client = client
        self.queue = queue
        # How long a claimed row stays this manager's without a renewal. A claim
        # is renewed while its operation runs, so only a stopped or stalled
        # manager loses it.
        self.lease_seconds = lease_seconds
        # The background auto-sync thread and a manual sync() read the same
        # pending rows, so only one sync may run at a time or an operation is
        # replayed twice (for remember, that stores the memory twice).
        self._sync_lock = threading.Lock()

    def sync(self, batch_size: int = 50) -> SyncStats:
        """Sync pending operations to backend.

        Args:
            batch_size: Number of operations per batch

        Returns:
            Sync statistics
        """
        with self._sync_lock:
            return self._sync_locked(batch_size)

    def _sync_locked(self, batch_size: int) -> SyncStats:
        start_time = time.time()
        stats = SyncStats()

        # Claim the rows in the shared queue, so another SyncManager or process
        # using the same database can't replay them at the same time. The queue
        # also keeps operations on one memory in order across managers.
        pending = self.queue.claim_pending(limit=batch_size, lease_seconds=self.lease_seconds)
        stats.total_operations = len(pending)

        for op in pending:
            token = op.claim_token
            # A claim can run out while earlier operations in the batch ran.
            if token is not None and not self.queue.renew_claim(op.id, token):
                stats.skipped += 1
                logger.warning(f"Operation {op.id} was claimed by another sync; skipped")
                continue
            try:
                with self._keep_claim(op):
                    result = self._execute_operation(op)
            except Exception as e:
                error_msg = str(e)
                try:
                    should_retry = self.queue.mark_failed(op.id, error_msg, claim_token=token)
                except StaleClaimError:
                    stats.skipped += 1
                    logger.warning(f"Operation {op.id} failed after its claim was lost: {e}")
                    continue
                if should_retry:
                    stats.retried += 1
                else:
                    stats.failed += 1
                    stats.errors.append(f"{op.id}: {error_msg}")
                logger.warning(f"Operation {op.id} failed: {e}")
                continue
            try:
                self.queue.mark_completed(op.id, claim_token=token)
            except StaleClaimError:
                # Another sync took the row over. For remember the replay is
                # idempotent, so its retry finds the memory this one stored.
                stats.skipped += 1
                logger.warning(f"Operation {op.id} ran, but its claim was lost first")
                continue
            if result is _NOT_STORED:
                stats.skipped += 1
            else:
                stats.successful += 1

        stats.duration_seconds = time.time() - start_time
        logger.info(
            f"Sync complete: {stats.successful} successful, "
            f"{stats.failed} failed, {stats.retried} retried"
        )
        return stats

    @contextlib.contextmanager
    def _keep_claim(self, op: QueuedOperation) -> Iterator[None]:
        """Renew the claim on ``op`` while it runs, so a slow backend call keeps it."""
        token = op.claim_token
        if token is None:
            yield
            return
        stop = threading.Event()

        def renew() -> None:
            while not stop.wait(max(self.lease_seconds / 3.0, 0.01)):
                if not self.queue.renew_claim(op.id, token):
                    return

        thread = threading.Thread(target=renew, name=f"claim-{op.id}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    @staticmethod
    def _remaining_ttl_days(op: QueuedOperation) -> Optional[float]:
        """Time to live left for a queued remember, counted from when it was queued.

        A memory that waits offline must not live longer than asked, so the
        queued time comes off its ``ttl_days``.
        """
        ttl_days = op.data.get("ttl_days")
        if ttl_days is None:
            return None
        try:
            queued_at = datetime.fromisoformat(op.created_at)
        except (TypeError, ValueError):
            return float(ttl_days)
        if queued_at.tzinfo is None:
            queued_at = queued_at.replace(tzinfo=timezone.utc)
        waited = (datetime.now(timezone.utc) - queued_at).total_seconds() / 86400.0
        return float(ttl_days) - max(waited, 0.0)

    def _execute_operation(self, op: QueuedOperation) -> Any:
        """Execute a queued operation."""
        if op.operation == OperationType.REMEMBER:
            kwargs = {
                "session_id": op.session_id,
                "type": op.data.get("type", "fact"),
                "importance": op.data.get("importance"),
                "tags": op.data.get("tags", []),
                **{key: op.data[key] for key in _REMEMBER_OPTIONAL_ARGS if key in op.data},
            }
            remaining = self._remaining_ttl_days(op)
            if remaining is not None:
                if remaining <= 0:
                    # It expired while queued; storing it now would bring back
                    # data that was meant to be gone.
                    logger.info(f"Queued memory {op.id} expired before it was synced")
                    return _NOT_STORED
                kwargs["ttl_days"] = remaining
            remember_once = getattr(self.client, "_remember_once", None)
            if callable(remember_once):
                # The queue row id stays the same across retries, so a replay
                # after a crash (the backend stored the memory but the row was
                # never marked done) finds that memory instead of storing it
                # again, and doesn't bring it back if it was removed since.
                # Other clients are called as before.
                stored = remember_once(op.id, op.data["text"], op.user_id, **kwargs)
                return _NOT_STORED if stored is None else stored
            return self.client.remember(text=op.data["text"], user_id=op.user_id, **kwargs)
        elif op.operation == OperationType.UPDATE:
            expires_at = op.data.get("expires_at")
            if isinstance(expires_at, str):
                expires_at = datetime.fromisoformat(expires_at)
            updated = self.client.update_memory(
                memory_id=op.data["memory_id"],
                text=op.data.get("text"),
                importance=op.data.get("importance"),
                tags=op.data.get("tags"),
                metadata=op.data.get("metadata"),
                expires_at=expires_at,
                confidence=op.data.get("confidence"),
                raise_on_error=True,
            )
            # update_memory returns None instead of raising when the memory is
            # missing; don't mark that as done, so it is retried and then shows
            # up as failed instead of silently vanishing from the queue.
            if updated is None:
                raise LookupError(f"Memory {op.data['memory_id']} was not updated")
            return updated
        elif op.operation == OperationType.DELETE:
            deleted = self.client.delete_memory(
                op.data["memory_id"],
                op.user_id,
                raise_on_error=True,
            )
            if not deleted:
                raise LookupError(f"Memory {op.data['memory_id']} was not deleted")
            return deleted
        else:
            raise ValueError(f"Unknown operation type: {op.operation}")
