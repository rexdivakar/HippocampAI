"""Search-related models and enums."""

import inspect
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class SearchMode(str, Enum):
    """Search mode for retrieval."""

    HYBRID = "hybrid"  # Vector + BM25 with RRF fusion
    VECTOR_ONLY = "vector_only"  # Vector search only
    KEYWORD_ONLY = "keyword_only"  # BM25 keyword search only
    GRAPH_HYBRID = "graph_hybrid"  # Vector + BM25 + Graph with RRF fusion


class SavedSearch(BaseModel):
    """Saved search query for quick retrieval."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    query: str
    user_id: str
    search_mode: SearchMode = SearchMode.HYBRID
    enable_reranking: bool = True
    filters: dict[str, Any] = Field(default_factory=dict)
    k: int = 5
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_used_at: Optional[datetime] = None
    use_count: int = 0
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def increment_usage(self) -> None:
        """Increment usage count and update last used timestamp."""
        self.use_count += 1
        self.last_used_at = datetime.now(timezone.utc)


class SearchSuggestion(BaseModel):
    """Auto-suggested search query based on history."""

    query: str
    confidence: float = Field(ge=0.0, le=1.0)
    frequency: int = 0  # How many times similar queries were used
    last_used: Optional[datetime] = None
    tags: list[str] = Field(default_factory=list)


class RetrievalMode(BaseModel):
    """Configuration for retrieval behavior."""

    search_mode: SearchMode = SearchMode.HYBRID
    enable_reranking: bool = True
    enable_score_breakdown: bool = True
    top_k_qdrant: int = 200
    top_k_final: int = 20
    weights: dict[str, float] = Field(
        default_factory=lambda: {"sim": 0.55, "rerank": 0.20, "recency": 0.15, "importance": 0.10}
    )


class RetentionPolicy(BaseModel):
    """Retention policy for automatic memory cleanup."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    user_id: Optional[str] = None  # None = global policy
    memory_type: Optional[str] = None  # None = all types
    retention_days: int = Field(ge=1)  # Days to keep
    min_importance: Optional[float] = None  # Keep if importance >= threshold
    min_access_count: Optional[int] = None  # Keep if accessed >= N times
    min_confidence: Optional[float] = None  # Keep if confidence >= threshold
    min_utility_score: Optional[float] = None  # Keep if metadata.utility_score >= threshold
    min_novelty_score: Optional[float] = None  # Keep if metadata.novelty_score >= threshold
    tags_to_preserve: list[str] = Field(default_factory=list)  # Keep memories with these tags
    preserve_pinned: bool = True  # Never auto-delete pinned/protected memories
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_run_at: Optional[datetime] = None
    deleted_count: int = 0

    def explain(
        self, memory_data: dict[str, Any], as_of: Optional[datetime] = None
    ) -> dict[str, Any]:
        """Return a deterministic, explainable retention decision for a memory.

        ``as_of`` evaluates the policy at another moment (default: now), e.g. at
        the time a memory leaves its retention window.
        """
        if not self.enabled:
            return {"decision": "keep", "reason": "policy_disabled", "age_days": None}

        created_at = memory_data.get("created_at")
        if not created_at:
            return {"decision": "keep", "reason": "missing_created_at", "age_days": None}
        if isinstance(created_at, str):
            from hippocampai.utils.time import parse_iso_datetime

            created_at = parse_iso_datetime(created_at)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        now = as_of or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        age_days = (now - created_at).days

        if age_days < self.retention_days:
            return {"decision": "keep", "reason": "within_retention_window", "age_days": age_days}

        metadata = memory_data.get("metadata") or {}
        if self.preserve_pinned:
            if any(
                bool(metadata.get(key))
                for key in ("pinned", "protected", "is_protected", "do_not_delete")
            ):
                return {"decision": "keep", "reason": "pinned_or_protected", "age_days": age_days}
            preserved_tags = {"pinned", "protected", "do_not_delete"}
            memory_tags = {str(tag).lower() for tag in (memory_data.get("tags") or [])}
            if memory_tags & preserved_tags:
                return {"decision": "keep", "reason": "pinned_or_protected", "age_days": age_days}

        if self.min_importance is not None:
            importance = memory_data.get("importance", 5.0)
            if importance >= self.min_importance:
                return {"decision": "keep", "reason": "importance_preserved", "age_days": age_days}

        if self.min_access_count is not None:
            access_count = memory_data.get("access_count", 0)
            if access_count >= self.min_access_count:
                return {
                    "decision": "keep",
                    "reason": "access_count_preserved",
                    "age_days": age_days,
                }

        if self.min_confidence is not None:
            confidence = memory_data.get("confidence", 0.0)
            if confidence >= self.min_confidence:
                return {
                    "decision": "keep",
                    "reason": "confidence_preserved",
                    "age_days": age_days,
                }

        if self.min_utility_score is not None:
            utility = metadata.get("utility_score")
            if utility is None:
                return {
                    "decision": "keep",
                    "reason": "utility_score_unknown",
                    "age_days": age_days,
                }
            if float(utility) >= self.min_utility_score:
                return {
                    "decision": "keep",
                    "reason": "utility_score_preserved",
                    "age_days": age_days,
                }

        if self.min_novelty_score is not None:
            novelty = metadata.get("novelty_score")
            if novelty is None:
                return {
                    "decision": "keep",
                    "reason": "novelty_score_unknown",
                    "age_days": age_days,
                }
            if float(novelty) >= self.min_novelty_score:
                return {
                    "decision": "keep",
                    "reason": "novelty_score_preserved",
                    "age_days": age_days,
                }

        if self.tags_to_preserve:
            memory_tags = set(memory_data.get("tags", []))
            if any(tag in memory_tags for tag in self.tags_to_preserve):
                return {"decision": "keep", "reason": "tag_preserved", "age_days": age_days}

        return {"decision": "delete", "reason": "eligible", "age_days": age_days}

    def should_delete(self, memory_data: dict[str, Any], as_of: Optional[datetime] = None) -> bool:
        """Return True only when the formulaic policy permits deletion."""
        if as_of is None or not accepts_as_of(self.explain):
            # Subclasses that override explain() with the older one-argument
            # signature keep working; they are evaluated at the current time.
            return bool(self.explain(memory_data)["decision"] == "delete")
        return bool(self.explain(memory_data, as_of=as_of)["decision"] == "delete")


def accepts_as_of(method: Any) -> bool:
    """Return True if a retention method can take the ``as_of`` keyword."""
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "as_of" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
