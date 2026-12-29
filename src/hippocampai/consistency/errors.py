"""Error types for durable mutation coordination."""

from __future__ import annotations

from typing import Any, Optional


class ConsistencyError(RuntimeError):
    """Base error for mutation consistency/versioning failures."""


class WriteBarrierError(ConsistencyError):
    """Raised when a coordinated backup/restore write barrier blocks a write."""


class TombstonedMemoryError(ConsistencyError):
    """Raised when a mutation would resurrect a durably tombstoned memory."""


class VersionConflictError(ConsistencyError):
    """Raised when an optimistic concurrency version check fails."""

    def __init__(self, memory_id: str, expected: int, actual: int) -> None:
        self.memory_id = memory_id
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Version conflict for memory {memory_id}: expected {expected}, actual {actual}"
        )


class IdempotencyConflictError(ConsistencyError):
    """Raised when the same idempotency key is reused with a different request."""


class StaleOperationError(ConsistencyError):
    """Raised when a mutation is superseded, fenced out or based on a newer version."""

    def __init__(self, operation_id: str, reason: str = "stale_operation") -> None:
        self.operation_id = operation_id
        self.reason = reason
        super().__init__(f"Mutation operation {operation_id} rejected: {reason}")


class OperationLeaseError(ConsistencyError):
    """Raised when another live worker holds the operation lease."""

    def __init__(self, operation_id: str, lease_owner: Optional[str] = None) -> None:
        self.operation_id = operation_id
        self.lease_owner = lease_owner
        super().__init__(
            f"Mutation operation {operation_id} is leased"
            + (f" by {lease_owner}" if lease_owner else "")
        )


class BatchPartialFailureError(ConsistencyError):
    """Raised when a coordinated batch has explicit item failures."""

    def __init__(self, batch_id: str, created: list[Any], errors: list[dict[str, Any]]) -> None:
        self.batch_id = batch_id
        self.created = created
        self.errors = errors
        super().__init__(
            f"Batch {batch_id} completed with {len(errors)} failed item(s); "
            f"{len(created)} item(s) succeeded"
        )
