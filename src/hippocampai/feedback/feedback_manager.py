"""Feedback manager for memory relevance scoring.

Feedback is stored as append-only durable events (per memory document updated
transactionally) so concurrent processes cannot lose each other's updates. Scores
are aggregated transactionally from the event list; legacy ``feedback`` documents
remain readable and are removed on forget.
"""

import logging
import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from hippocampai.consistency.lifecycle_store import LifecycleStateStore

logger = logging.getLogger(__name__)

FEEDBACK_EVENTS_NAMESPACE = "feedback_events"
LEGACY_FEEDBACK_NAMESPACE = "feedback"


class FeedbackType(str, Enum):
    """Types of feedback on retrieved memories."""

    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    OUTDATED = "outdated"


_FEEDBACK_SCORES: dict[FeedbackType, float] = {
    FeedbackType.RELEVANT: 1.0,
    FeedbackType.PARTIALLY_RELEVANT: 0.6,
    FeedbackType.NOT_RELEVANT: 0.0,
    FeedbackType.OUTDATED: 0.1,
}


class FeedbackEvent(BaseModel):
    """A single append-only feedback event on a memory."""

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    memory_id: str
    user_id: str
    query: str = ""
    feedback_type: FeedbackType
    score: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _parse_events(rows: Any) -> list[FeedbackEvent]:
    events: list[FeedbackEvent] = []
    if not isinstance(rows, list):
        return events
    for row in rows:
        try:
            events.append(FeedbackEvent(**row))
        except Exception:  # noqa: BLE001
            continue
    return events


def aggregate_feedback_events(
    events: list[FeedbackEvent],
    *,
    user_id: Optional[str] = None,
    window_days: int = 90,
    half_life_days: int = 30,
    now: Optional[datetime] = None,
) -> float:
    """Compute exponentially-weighted rolling average from append-only events."""
    scoped = [event for event in events if user_id is None or event.user_id == user_id]
    if not scoped:
        return 0.5
    now = now or datetime.now(timezone.utc)
    cutoff_seconds = window_days * 86400
    decay_lambda = 0.693 / half_life_days
    weighted_sum = 0.0
    weight_total = 0.0
    for event in scoped:
        timestamp = event.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        age_days = (now - timestamp).total_seconds() / 86400
        if age_days < 0:
            age_days = 0.0
        if age_days * 86400 > cutoff_seconds:
            continue
        weight = math.exp(-decay_lambda * age_days)
        weighted_sum += event.score * weight
        weight_total += weight
    if weight_total <= 0:
        return 0.5
    return weighted_sum / weight_total


class FeedbackManager:
    """Manages append-only feedback events and computes rolling feedback scores."""

    def __init__(
        self,
        feedback_window_days: int = 90,
        half_life_days: int = 30,
        state_store: Optional[LifecycleStateStore] = None,
        memory_validator: Optional[Any] = None,
    ) -> None:
        self.feedback_window_days = feedback_window_days
        self.half_life_days = half_life_days
        self._feedback: dict[str, list[FeedbackEvent]] = {}
        self._state_store = state_store
        self._memory_validator = memory_validator
        if state_store is not None:
            try:
                legacy = state_store.list(LEGACY_FEEDBACK_NAMESPACE)
                modern = state_store.list(FEEDBACK_EVENTS_NAMESPACE)
                for memory_id, data in legacy.items():
                    rows = data.get("events", []) if isinstance(data, dict) else data
                    events = _parse_events(rows)
                    if events:
                        self._feedback[memory_id] = events
                # Append-only events are authoritative when present for a memory.
                for memory_id, data in modern.items():
                    rows = data.get("events", []) if isinstance(data, dict) else data
                    events = _parse_events(rows)
                    self._feedback[memory_id] = events
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load persisted feedback: %s", type(exc).__name__)

    def set_memory_validator(self, validator: Optional[Any]) -> None:
        """Install a callback that rejects feedback for missing/tombstoned memories."""
        self._memory_validator = validator

    def _read_events(self, memory_id: str) -> list[FeedbackEvent]:
        """Read current events from durable append-only storage (transactional snapshot)."""
        if self._state_store is not None:
            try:
                doc = self._state_store.get(FEEDBACK_EVENTS_NAMESPACE, memory_id)
                if isinstance(doc, dict):
                    events = _parse_events(doc.get("events", []))
                    self._feedback[memory_id] = events
                    return events
                legacy = self._state_store.get(LEGACY_FEEDBACK_NAMESPACE, memory_id)
                if isinstance(legacy, dict):
                    rows = legacy.get("events", []) if isinstance(legacy, dict) else legacy
                    events = _parse_events(rows)
                    self._feedback[memory_id] = events
                    return events
                # Durable store is authoritative: another process may have
                # deleted this memory's feedback, so do not serve stale cache.
                self._feedback.pop(memory_id, None)
                return []
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read feedback for %s: %s", memory_id, type(exc).__name__)
        return list(self._feedback.get(memory_id, []))

    def _persist_memory(self, memory_id: str) -> None:
        """Backward-compatible full-document write; new writes use append_event."""
        if self._state_store is None:
            return
        events = self._feedback.get(memory_id, [])
        try:
            self._state_store.put(
                FEEDBACK_EVENTS_NAMESPACE,
                memory_id,
                {"events": [event.model_dump(mode="json") for event in events]},
                user_id=events[0].user_id if events else None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not persist feedback for %s: %s", memory_id, type(exc).__name__)

    def record_feedback(
        self,
        memory_id: str,
        user_id: str,
        feedback_type: FeedbackType,
        query: str = "",
    ) -> FeedbackEvent:
        """Append one feedback event atomically to the durable event log."""
        validator = self._memory_validator
        if callable(validator):
            try:
                valid = bool(validator(memory_id, user_id))
            except Exception:  # noqa: BLE001 - fail closed for tombstoned/missing checks
                valid = False
            if not valid:
                raise ValueError(
                    f"Memory {memory_id} is missing, deleted, or not owned by {user_id}"
                )
        score = _FEEDBACK_SCORES.get(feedback_type, 0.5)
        event = FeedbackEvent(
            memory_id=memory_id,
            user_id=user_id,
            query=query,
            feedback_type=feedback_type,
            score=score,
        )

        if self._state_store is not None:
            event_json = event.model_dump(mode="json")

            def _append(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
                if isinstance(existing, dict):
                    events = list(existing.get("events", []))
                elif isinstance(existing, list):
                    events = list(existing)
                else:
                    events = []
                events.append(event_json)
                return {"events": events}

            updated = self._state_store.update(
                FEEDBACK_EVENTS_NAMESPACE, memory_id, _append, user_id=user_id
            )
            self._feedback[memory_id] = _parse_events(updated.get("events", []))
        else:
            self._feedback.setdefault(memory_id, []).append(event)

        logger.debug(
            "Recorded feedback for memory %s: %s (score=%.2f)",
            memory_id,
            feedback_type.value,
            score,
        )
        return event

    def get_memory_feedback_score(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
    ) -> float:
        """Compute the exponentially-weighted rolling average feedback score."""
        events = self._read_events(memory_id)
        return aggregate_feedback_events(
            events,
            user_id=user_id,
            window_days=self.feedback_window_days,
            half_life_days=self.half_life_days,
        )

    def get_memory_feedback_scores(
        self,
        memory_ids: list[str],
        user_id: Optional[str] = None,
    ) -> dict[str, float]:
        """Compute feedback scores for many memories with one durable read."""
        unique = [str(mid) for mid in dict.fromkeys(memory_ids)]
        if not unique:
            return {}
        events_by_id: dict[str, list[FeedbackEvent]] = {}
        if self._state_store is not None:
            try:
                modern = self._state_store.get_many(FEEDBACK_EVENTS_NAMESPACE, unique)
                missing = [mid for mid in unique if mid not in modern]
                legacy = (
                    self._state_store.get_many(LEGACY_FEEDBACK_NAMESPACE, missing)
                    if missing
                    else {}
                )
                for mid in unique:
                    doc = modern.get(mid)
                    if isinstance(doc, dict):
                        events = _parse_events(doc.get("events", []))
                    else:
                        legacy_doc = legacy.get(mid)
                        if isinstance(legacy_doc, dict):
                            rows = (
                                legacy_doc.get("events", [])
                                if isinstance(legacy_doc, dict)
                                else legacy_doc
                            )
                            events = _parse_events(rows)
                        else:
                            events = list(self._feedback.get(mid, []))
                    if mid in modern or mid in legacy:
                        self._feedback[mid] = events
                    events_by_id[mid] = events
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not batch-read feedback: %s", type(exc).__name__)
        for mid in unique:
            if mid not in events_by_id:
                events_by_id[mid] = list(self._feedback.get(mid, []))
        return {
            mid: aggregate_feedback_events(
                events_by_id[mid],
                user_id=user_id,
                window_days=self.feedback_window_days,
                half_life_days=self.half_life_days,
            )
            for mid in unique
        }

    def get_feedback_events(
        self,
        memory_id: str,
        limit: int = 100,
        user_id: Optional[str] = None,
    ) -> list[FeedbackEvent]:
        """Get feedback events for a memory, newest first."""
        events = self._read_events(memory_id)
        if user_id is not None:
            events = [event for event in events if event.user_id == user_id]
        sorted_events = sorted(events, key=lambda e: e.timestamp, reverse=True)
        return sorted_events[:limit]

    def get_user_feedback_events(
        self, user_id: str, limit: int = 10000
    ) -> list[FeedbackEvent]:
        """Return all persisted feedback events owned by *user_id*, newest first."""
        events = [
            event
            for event in self._all_persisted_events()
            if event.user_id == user_id
        ]
        events.sort(key=lambda event: event.timestamp, reverse=True)
        return events[:limit]

    def remove_memory(self, memory_id: str) -> bool:
        """Purge all feedback events for a deleted memory."""
        events = self._feedback.pop(memory_id, None)
        deleted_any = bool(events)
        if self._state_store is not None:
            try:
                deleted_any = (
                    self._state_store.delete(FEEDBACK_EVENTS_NAMESPACE, memory_id)
                    or self._state_store.delete(LEGACY_FEEDBACK_NAMESPACE, memory_id)
                    or deleted_any
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not delete persisted feedback for %s: %s",
                    memory_id,
                    type(exc).__name__,
                )
        return deleted_any

    def _all_persisted_events(self) -> list[FeedbackEvent]:
        if self._state_store is None:
            return [event for events in self._feedback.values() for event in events]
        all_events: list[FeedbackEvent] = []
        try:
            legacy = self._state_store.list(LEGACY_FEEDBACK_NAMESPACE)
            modern = self._state_store.list(FEEDBACK_EVENTS_NAMESPACE)
            memory_ids = set(legacy) | set(modern)
            for memory_id in memory_ids:
                source = modern.get(memory_id, legacy.get(memory_id))
                rows = source.get("events", []) if isinstance(source, dict) else source
                all_events.extend(_parse_events(rows))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not list feedback events: %s", type(exc).__name__)
            return [event for events in self._feedback.values() for event in events]
        return all_events

    def get_user_feedback_stats(self, user_id: str) -> dict[str, int]:
        """Get feedback statistics for a user."""
        stats: dict[str, int] = {"total": 0}
        for ft in FeedbackType:
            stats[ft.value] = 0
        for event in self._all_persisted_events():
            if event.user_id == user_id:
                stats["total"] += 1
                stats[event.feedback_type.value] += 1
        return stats

    def get_aggregated_score(
        self, memory_id: str, user_id: Optional[str] = None
    ) -> Optional[dict[str, float]]:
        """Get aggregated feedback info for a memory."""
        events = self._read_events(memory_id)
        if user_id is not None:
            events = [event for event in events if event.user_id == user_id]
        if not events:
            return None
        score = aggregate_feedback_events(
            events,
            user_id=user_id,
            window_days=self.feedback_window_days,
            half_life_days=self.half_life_days,
        )
        breakdown: dict[str, int] = {}
        for ft in FeedbackType:
            breakdown[ft.value] = sum(1 for e in events if e.feedback_type == ft)
        return {
            "score": score,
            "event_count": float(len(events)),
            **{k: float(v) for k, v in breakdown.items()},
        }
