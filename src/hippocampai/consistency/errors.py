"""Error types for durable mutation coordination."""


class ConsistencyError(RuntimeError):
    """Base error for mutation consistency/versioning failures."""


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
