"""Memory models and enums."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from hippocampai.utils.time import parse_iso_datetime


class MemoryType(str, Enum):
    PREFERENCE = "preference"
    FACT = "fact"
    GOAL = "goal"
    HABIT = "habit"
    EVENT = "event"
    CONTEXT = "context"
    SUMMARY = "summary"  # Compacted/consolidated memories
    PROCEDURAL = "procedural"  # Behavioral rules / prompt self-optimization
    PROSPECTIVE = "prospective"  # Remembering to remember (future intentions)


class Memory(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    user_id: str
    session_id: Optional[str] = None
    type: MemoryType
    importance: float = Field(default=5.0, ge=0.0, le=10.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None  # TTL support
    access_count: int = 0
    text_length: int = 0  # Character count
    token_count: int = 0  # Approximate token count
    metadata: dict[str, Any] = Field(default_factory=dict)
    hierarchy: Optional[dict[str, Any]] = None

    # Multi-agent support (optional for backward compatibility)
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    visibility: Optional[str] = None  # "private", "shared", "public"

    # Graph features (optional)
    entities: Optional[dict[str, list[str]]] = None
    facts: Optional[list[str]] = None
    relationships: Optional[list[dict[str, Any]]] = None
    embedding: Optional[list[float]] = None
    rank: Optional[float] = None

    # Lifecycle/archival support
    is_archived: bool = False
    promotion_count: int = 0

    @field_validator("created_at", "updated_at", "expires_at")
    @classmethod
    def _assume_utc(cls, value: Optional[datetime]) -> Optional[datetime]:
        """Treat timezone-free timestamps as UTC so they compare with aware ``now()``."""
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    # Alias for backward compatibility
    @property
    def memory_type(self) -> MemoryType:
        """Alias for type field for backward compatibility."""
        return self.type

    def collection_name(self, facts_col: str, prefs_col: str) -> str:
        """Route to appropriate collection."""
        if self.type in {
            MemoryType.PREFERENCE,
            MemoryType.GOAL,
            MemoryType.HABIT,
            MemoryType.PROCEDURAL,
            MemoryType.PROSPECTIVE,
        }:
            return prefs_col
        return facts_col

    def is_expired(self) -> bool:
        """Check if memory has expired."""
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at

    @property
    def is_quarantined(self) -> bool:
        """Whether this memory is hidden from retrieval by trust/quarantine controls."""
        if self.metadata.get("quarantined"):
            return True
        trust = self.metadata.get("trust")
        return bool(isinstance(trust, dict) and trust.get("quarantined"))

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate token count (rough approximation: 4 chars ≈ 1 token)."""
        return len(text) // 4

    def calculate_size_metrics(self) -> None:
        """Calculate and update size metrics."""
        self.text_length = len(self.text)
        self.token_count = self.estimate_tokens(self.text)


def is_active_payload(payload: dict[str, Any]) -> bool:
    """Check that a stored memory payload is neither archived, expired nor quarantined."""
    if payload.get("is_deleted") or payload.get("is_archived"):
        return False
    metadata = payload.get("metadata") or {}
    if isinstance(metadata, dict):
        if metadata.get("quarantined"):
            return False
        if metadata.get("retracted"):
            return False
        if metadata.get("lineage_invalid") or metadata.get("lineage_status") == "invalid":
            return False
        trust = metadata.get("trust")
        if isinstance(trust, dict) and trust.get("quarantined"):
            return False
    expires_at = payload.get("expires_at")
    if expires_at is None:
        return True
    if isinstance(expires_at, str):
        expires_at = parse_iso_datetime(expires_at)
    return bool(datetime.now(timezone.utc) <= expires_at)


class RetrievalResult(BaseModel):
    memory: Memory
    score: float
    breakdown: dict[str, Any] = Field(default_factory=dict)


class RetrievalQuery(BaseModel):
    query: str
    user_id: str
    session_id: Optional[str] = None
    k: int = 5
    filters: Optional[dict[str, Any]] = None
