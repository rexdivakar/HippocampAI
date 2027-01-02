"""Sync manager for offline operations."""

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from hippocampai.offline.queue import OfflineQueue, OperationType, QueuedOperation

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

    def __init__(self, client: "MemoryClient", queue: OfflineQueue):
        self.client = client
        self.queue = queue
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
        # using the same database can't replay them at the same time.
        pending = self.queue.claim_pending(limit=batch_size)
        stats.total_operations = len(pending)

        # Operations on one memory must apply in order. Once one of them fails
        # and stays queued, later ones for that memory wait, or an older update
        # retried next time would overwrite a newer one.
        blocked_memories: set[str] = set()

        for op in pending:
            memory_id = op.data.get("memory_id") if isinstance(op.data, dict) else None
            if memory_id is not None and memory_id in blocked_memories:
                self.queue.release(op.id)
                stats.skipped += 1
                continue
            try:
                self._execute_operation(op)
                self.queue.mark_completed(op.id)
                stats.successful += 1
            except Exception as e:
                error_msg = str(e)
                should_retry = self.queue.mark_failed(op.id, error_msg)
                if should_retry:
                    stats.retried += 1
                    if memory_id is not None:
                        blocked_memories.add(memory_id)
                else:
                    stats.failed += 1
                    stats.errors.append(f"{op.id}: {error_msg}")
                logger.warning(f"Operation {op.id} failed: {e}")

        stats.duration_seconds = time.time() - start_time
        logger.info(
            f"Sync complete: {stats.successful} successful, "
            f"{stats.failed} failed, {stats.retried} retried"
        )
        return stats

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
            remember_once = getattr(self.client, "_remember_once", None)
            if callable(remember_once):
                # The queue row id stays the same across retries, so a replay
                # after a crash (the backend stored the memory but the row was
                # never marked done) finds that memory instead of storing it
                # again. Other clients are called as before.
                return remember_once(op.id, op.data["text"], op.user_id, **kwargs)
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
