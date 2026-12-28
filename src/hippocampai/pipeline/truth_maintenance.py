"""Truth Maintenance System (TMS) for tracking belief states and evidence chains.

Manages belief records, contradiction detection, confidence propagation,
and automated belief revision. Integrates with the existing MemoryConflictResolver.
"""

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.pipeline.conflict_resolution import MemoryConflictResolver

logger = logging.getLogger(__name__)


class BeliefState(str, Enum):
    """State of a belief in the truth maintenance system."""

    ACTIVE = "active"
    RETRACTED = "retracted"
    SUSPENDED = "suspended"
    CONTRADICTED = "contradicted"
    SUPERSEDED = "superseded"


class JustificationType(str, Enum):
    """How a belief was justified."""

    DIRECT_OBSERVATION = "direct_observation"
    INFERENCE = "inference"
    USER_STATED = "user_stated"
    LLM_EXTRACTED = "llm_extracted"
    TEMPORAL_PATTERN = "temporal_pattern"


class Justification(BaseModel):
    """A justification for a belief."""

    type: JustificationType
    source_memory_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BeliefRevision(BaseModel):
    """A revision event for a belief."""

    revision_id: str = Field(default_factory=lambda: str(uuid4()))
    belief_id: str
    old_state: BeliefState
    new_state: BeliefState
    old_confidence: float
    new_confidence: float
    reason: str = ""
    triggered_by: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BeliefRecord(BaseModel):
    """A belief tracked by the truth maintenance system."""

    belief_id: str = Field(default_factory=lambda: str(uuid4()))
    memory_id: str
    user_id: str
    text: str
    state: BeliefState = BeliefState.ACTIVE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    justifications: list[Justification] = Field(default_factory=list)
    revisions: list[BeliefRevision] = Field(default_factory=list)
    contradicts: list[str] = Field(default_factory=list)
    supported_by: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ContradictionLink(BaseModel):
    """A link between two contradicting beliefs."""

    link_id: str = Field(default_factory=lambda: str(uuid4()))
    belief_a_id: str
    belief_b_id: str
    conflict_type: str
    detected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    resolved: bool = False
    resolution_strategy: Optional[str] = None
    evidence_memory_ids: list[str] = Field(default_factory=list)
    resolution_evidence: Optional[str] = None
    resolved_at: Optional[datetime] = None


class TruthMaintenanceSystem:
    """Tracks belief states, evidence chains, and performs automated belief revision.

    Integrates with the existing MemoryConflictResolver for contradiction detection.
    """

    def __init__(
        self,
        conflict_resolver: MemoryConflictResolver,
        config: object,
        state_store: Optional[LifecycleStateStore] = None,
    ) -> None:
        self.conflict_resolver = conflict_resolver
        self.config = config
        self._state_store = state_store

        # In-memory storage (hydrated from durable state when configured)
        self._beliefs: dict[str, BeliefRecord] = {}
        self._beliefs_by_memory: dict[str, str] = {}
        self._contradictions: dict[str, ContradictionLink] = {}
        self._user_beliefs: dict[str, list[str]] = {}

        if state_store is not None:
            try:
                for belief_id, data in state_store.list("tms_belief").items():
                    try:
                        belief = BeliefRecord(**data)
                    except Exception:  # noqa: BLE001
                        logger.warning("Skipping invalid persisted belief %s", belief_id)
                        continue
                    self._beliefs[belief.belief_id] = belief
                    self._beliefs_by_memory[belief.memory_id] = belief.belief_id
                    self._user_beliefs.setdefault(belief.user_id, []).append(belief.belief_id)
                for link_id, data in state_store.list("tms_contradiction").items():
                    try:
                        link = ContradictionLink(**data)
                    except Exception:  # noqa: BLE001
                        logger.warning("Skipping invalid persisted contradiction %s", link_id)
                        continue
                    self._contradictions[link.link_id] = link
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load persisted TMS state: %s", type(exc).__name__)

        self._state_generation = 0
        if state_store is not None:
            try:
                meta = state_store.get("tms_meta", "generation")
                if isinstance(meta, dict):
                    self._state_generation = int(meta.get("generation", 0))
            except Exception:  # noqa: BLE001
                self._state_generation = 0

        # Config values with defaults
        self._retraction_threshold: float = getattr(
            config, "tms_retraction_confidence_threshold", 0.3
        )
        self._contradiction_penalty: float = getattr(config, "tms_contradiction_penalty", 0.5)

    def _bump_generation(self) -> None:
        if self._state_store is None:
            return
        try:

            def _inc(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
                current = int(existing.get("generation", 0)) if isinstance(existing, dict) else 0
                return {"generation": current + 1}

            updated = self._state_store.update("tms_meta", "generation", _inc)
            self._state_generation = int(updated.get("generation", self._state_generation + 1))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not update TMS generation: %s", type(exc).__name__)

    def _reload_from_store(self) -> None:
        if self._state_store is None:
            return
        beliefs: dict[str, BeliefRecord] = {}
        by_memory: dict[str, str] = {}
        user_beliefs: dict[str, list[str]] = {}
        contradictions: dict[str, ContradictionLink] = {}
        try:
            for belief_id, data in self._state_store.list("tms_belief").items():
                try:
                    belief = BeliefRecord(**data)
                except Exception:  # noqa: BLE001
                    continue
                beliefs[belief.belief_id] = belief
                by_memory[belief.memory_id] = belief.belief_id
                user_beliefs.setdefault(belief.user_id, []).append(belief.belief_id)
            for link_id, data in self._state_store.list("tms_contradiction").items():
                try:
                    link = ContradictionLink(**data)
                except Exception:  # noqa: BLE001
                    continue
                contradictions[link.link_id] = link
            meta = self._state_store.get("tms_meta", "generation")
            generation = int(meta.get("generation", 0)) if isinstance(meta, dict) else 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not refresh TMS state: %s", type(exc).__name__)
            return
        self._beliefs = beliefs
        self._beliefs_by_memory = by_memory
        self._user_beliefs = user_beliefs
        self._contradictions = contradictions
        self._state_generation = generation

    def _sync_from_store(self) -> None:
        """Refresh process-local cache when another process committed TMS changes."""
        if self._state_store is None:
            return
        try:
            meta = self._state_store.get("tms_meta", "generation")
            generation = int(meta.get("generation", 0)) if isinstance(meta, dict) else 0
        except Exception:  # noqa: BLE001
            return
        if generation != self._state_generation:
            self._reload_from_store()

    def _persist_belief(self, belief: BeliefRecord) -> None:
        """Persist only the changed belief document in one durable write."""
        if self._state_store is None:
            return
        try:
            self._state_store.put(
                "tms_belief",
                belief.belief_id,
                belief.model_dump(mode="json"),
                user_id=belief.user_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not persist TMS belief %s: %s", belief.belief_id, type(exc).__name__
            )

    def _persist_link(self, link: ContradictionLink) -> None:
        """Persist only the changed contradiction relationship."""
        if self._state_store is None:
            return
        try:
            self._state_store.put(
                "tms_contradiction",
                link.link_id,
                link.model_dump(mode="json"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not persist TMS contradiction %s: %s", link.link_id, type(exc).__name__
            )

    def _persist_all(self) -> None:
        """Explicit full flush/rebuild helper (not used by incremental mutations)."""
        for belief in list(self._beliefs.values()):
            self._persist_belief(belief)
        for link in list(self._contradictions.values()):
            self._persist_link(link)

    def _remove_beliefs_for_memory(
        self, memory_id: str, *, scrub_sources: bool = False
    ) -> list[str]:
        """Remove every belief record attached to one memory and clean references."""
        belief_ids = {
            belief_id
            for belief_id, belief in self._beliefs.items()
            if str(belief.memory_id) == str(memory_id)
        }
        mapped = self._beliefs_by_memory.get(memory_id)
        if mapped:
            belief_ids.add(mapped)
        if not belief_ids:
            return []
        # Propagate lost support before deleting the supporting records.
        for belief_id in list(belief_ids):
            if belief_id in self._beliefs:
                self.propagate_confidence(belief_id)
        removed_link_ids: list[str] = []
        for link_id, link in list(self._contradictions.items()):
            if link.belief_a_id in belief_ids or link.belief_b_id in belief_ids:
                self._contradictions.pop(link_id, None)
                removed_link_ids.append(link_id)
        dirty_others: dict[str, BeliefRecord] = {}
        for other in self._beliefs.values():
            if other.belief_id in belief_ids:
                continue
            changed = False
            if any(bid in belief_ids for bid in other.supported_by):
                other.supported_by = [
                    bid for bid in other.supported_by if bid not in belief_ids
                ]
                changed = True
            if any(bid in belief_ids for bid in other.contradicts):
                other.contradicts = [
                    bid for bid in other.contradicts if bid not in belief_ids
                ]
                changed = True
            if scrub_sources:
                for justification in other.justifications:
                    if memory_id in {
                        str(item) for item in justification.source_memory_ids
                    }:
                        justification.source_memory_ids = [
                            item
                            for item in justification.source_memory_ids
                            if str(item) != str(memory_id)
                        ]
                        changed = True
            if changed:
                dirty_others[other.belief_id] = other
        removed_beliefs: list[BeliefRecord] = []
        for belief_id in belief_ids:
            belief = self._beliefs.pop(belief_id, None)
            if belief is None:
                continue
            removed_beliefs.append(belief)
            user_list = self._user_beliefs.get(belief.user_id, [])
            remaining = [bid for bid in user_list if bid != belief_id]
            if remaining:
                self._user_beliefs[belief.user_id] = remaining
            else:
                self._user_beliefs.pop(belief.user_id, None)
            if self._beliefs_by_memory.get(memory_id) == belief_id:
                self._beliefs_by_memory.pop(memory_id, None)
            if self._state_store is not None:
                try:
                    self._state_store.delete("tms_belief", belief_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Could not delete persisted TMS belief %s: %s",
                        belief_id,
                        type(exc).__name__,
                    )
            # Drop content-bearing fields from removed objects as well.
            belief.text = ""
            belief.justifications = []
            belief.supported_by = []
            belief.contradicts = []
        if self._state_store is not None:
            for link_id in removed_link_ids:
                try:
                    self._state_store.delete("tms_contradiction", link_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Could not delete persisted TMS contradiction %s: %s",
                        link_id,
                        type(exc).__name__,
                    )
        for other in dirty_others.values():
            self._persist_belief(other)
        if removed_beliefs:
            self._bump_generation()
        return [belief.belief_id for belief in removed_beliefs]

    def evaluate_belief(
        self,
        memory_id: str,
        text: str,
        user_id: str,
        confidence: float = 1.0,
        justification_type: str = "direct_observation",
        source_memory_ids: Optional[list[str]] = None,
    ) -> BeliefRecord:
        """Evaluate and register a belief from a memory.

        Creates a new BeliefRecord, detects contradictions with existing beliefs,
        and returns the record.
        """
        # Parse justification type
        self._sync_from_store()
        # Re-evaluating the same memory replaces its prior record(s) instead of
        # orphaning stale belief documents that could outlive a delete.
        if memory_id in self._beliefs_by_memory or any(
            str(belief.memory_id) == str(memory_id) for belief in self._beliefs.values()
        ):
            self._remove_beliefs_for_memory(memory_id)
        try:
            j_type = JustificationType(justification_type)
        except ValueError:
            j_type = JustificationType.DIRECT_OBSERVATION

        evidence_ids = list(dict.fromkeys([*(source_memory_ids or []), memory_id]))
        justification = Justification(
            type=j_type,
            source_memory_ids=evidence_ids,
            confidence=confidence,
            reasoning=f"Belief from memory {memory_id}",
        )

        belief = BeliefRecord(
            memory_id=memory_id,
            user_id=user_id,
            text=text,
            confidence=min(max(confidence, 0.0), 1.0),
            justifications=[justification],
        )
        if source_memory_ids:
            belief.supported_by = list(
                dict.fromkeys(
                    bid
                    for src in source_memory_ids
                    for bid in [self._beliefs_by_memory.get(str(src))]
                    if bid and bid != belief.belief_id
                )
            )

        # Store the belief
        self._beliefs[belief.belief_id] = belief
        self._beliefs_by_memory[memory_id] = belief.belief_id

        if user_id not in self._user_beliefs:
            self._user_beliefs[user_id] = []
        self._user_beliefs[user_id].append(belief.belief_id)

        # Detect contradictions with existing beliefs for this user
        existing_beliefs = [
            self._beliefs[bid]
            for bid in self._user_beliefs.get(user_id, [])
            if bid != belief.belief_id and self._beliefs[bid].state == BeliefState.ACTIVE
        ]

        contradictions = self.detect_contradictions(belief, existing_beliefs)
        dirty_others: dict[str, BeliefRecord] = {}
        for link in contradictions:
            belief.contradicts.append(link.belief_a_id)
            other_belief = self._beliefs.get(link.belief_a_id)
            if other_belief:
                other_belief.contradicts.append(belief.belief_id)
                dirty_others[other_belief.belief_id] = other_belief
                link.evidence_memory_ids = list(
                    dict.fromkeys([other_belief.memory_id, belief.memory_id])
                )
                # Temporal knowledge updates supersede the older belief while
                # retaining the evidence link/revision audit trail.
                if link.conflict_type in {
                    "value_change",
                    "temporal_inconsistency",
                    "knowledge_update",
                }:
                    other_belief.state = BeliefState.SUPERSEDED
                    other_belief.updated_at = datetime.now(timezone.utc)
                    other_belief.revisions.append(
                        BeliefRevision(
                            belief_id=other_belief.belief_id,
                            old_state=BeliefState.ACTIVE,
                            new_state=BeliefState.SUPERSEDED,
                            old_confidence=other_belief.confidence,
                            new_confidence=other_belief.confidence,
                            reason=(
                                f"Superseded by newer belief from memory {memory_id} "
                                f"({link.conflict_type})"
                            ),
                            triggered_by=belief.belief_id,
                        )
                    )
                    link.resolved = True
                    link.resolution_strategy = "temporal_knowledge_update"
                    link.resolution_evidence = memory_id
                    link.resolved_at = datetime.now(timezone.utc)
                    # The winning (new) belief retains its stated confidence and
                    # active state even when the generic contradiction penalty
                    # would have pushed it below the retraction threshold.
                    belief.confidence = min(max(confidence, 0.0), 1.0)
                    belief.state = BeliefState.ACTIVE
                    belief.updated_at = datetime.now(timezone.utc)
                    self._persist_link(link)
                dirty_others[other_belief.belief_id] = other_belief

        logger.info(
            "Evaluated belief %s for memory %s, contradictions=%d",
            belief.belief_id,
            memory_id,
            len(contradictions),
        )
        self._persist_belief(belief)
        for other in dirty_others.values():
            self._persist_belief(other)
        self._bump_generation()
        return belief

    def get_belief(self, belief_id: str) -> Optional[BeliefRecord]:
        """Get a belief by its ID."""
        self._sync_from_store()
        return self._beliefs.get(belief_id)

    def get_belief_by_memory(self, memory_id: str) -> Optional[BeliefRecord]:
        """Get a belief by its associated memory ID."""
        self._sync_from_store()
        belief_id = self._beliefs_by_memory.get(memory_id)
        if belief_id:
            return self._beliefs.get(belief_id)
        return None

    def detect_contradictions(
        self,
        belief: BeliefRecord,
        existing_beliefs: list[BeliefRecord],
    ) -> list[ContradictionLink]:
        """Detect contradictions between a belief and existing beliefs.

        Delegates to the conflict_resolver's detect_conflicts for semantic analysis,
        using lightweight Memory-like objects.
        """
        if not existing_beliefs:
            return []
        self._sync_from_store()

        links: list[ContradictionLink] = []

        # Use simple text overlap heuristic for contradiction detection
        # (avoids requiring full Memory objects with embeddings)
        from hippocampai.models.memory import Memory, MemoryType

        new_memory = Memory(
            text=belief.text,
            user_id=belief.user_id,
            type=MemoryType.FACT,
        )

        existing_memories = [
            Memory(
                text=eb.text,
                user_id=eb.user_id,
                type=MemoryType.FACT,
            )
            for eb in existing_beliefs
        ]

        try:
            conflicts = self.conflict_resolver.detect_conflicts(
                new_memory, existing_memories, check_llm=False
            )
        except Exception as e:
            logger.warning(f"Contradiction detection failed: {e}")
            return links

        dirty: dict[str, BeliefRecord] = {}
        for conflict in conflicts:
            # Map conflict back to belief IDs
            # conflict.memory_1 is the existing memory that matched
            matching_idx = next(
                (j for j, em in enumerate(existing_memories) if em.id == conflict.memory_1.id),
                None,
            )
            if matching_idx is not None and matching_idx < len(existing_beliefs):
                other_belief = existing_beliefs[matching_idx]
                link = ContradictionLink(
                    belief_a_id=other_belief.belief_id,
                    belief_b_id=belief.belief_id,
                    conflict_type=conflict.conflict_type.value,
                    evidence_memory_ids=[other_belief.memory_id, belief.memory_id],
                )
                self._contradictions[link.link_id] = link
                links.append(link)
                self._persist_link(link)

                # Apply contradiction penalty to both beliefs
                self._apply_contradiction_penalty(belief)
                self._apply_contradiction_penalty(other_belief)
                dirty[belief.belief_id] = belief
                dirty[other_belief.belief_id] = other_belief

        for changed in dirty.values():
            self._persist_belief(changed)
        if links:
            self._bump_generation()
        return links

    def _apply_contradiction_penalty(self, belief: BeliefRecord) -> None:
        """Apply a confidence penalty to a contradicted belief."""
        old_confidence = belief.confidence
        belief.confidence = max(0.0, belief.confidence * (1.0 - self._contradiction_penalty))
        if belief.confidence < self._retraction_threshold:
            if belief.state == BeliefState.ACTIVE:
                belief.state = BeliefState.CONTRADICTED
        belief.updated_at = datetime.now(timezone.utc)

        if old_confidence != belief.confidence:
            revision = BeliefRevision(
                belief_id=belief.belief_id,
                old_state=BeliefState.ACTIVE,
                new_state=belief.state,
                old_confidence=old_confidence,
                new_confidence=belief.confidence,
                reason="Contradiction detected",
            )
            belief.revisions.append(revision)

    def propagate_confidence(self, belief_id: str) -> None:
        """Propagate confidence changes when a supporting belief is retracted.

        Reduces confidence of beliefs that depend on this one.
        """
        self._sync_from_store()
        belief = self._beliefs.get(belief_id)
        if belief is None:
            return

        # Find beliefs that list this belief as a support
        changed_any = False
        for other_id, other_belief in self._beliefs.items():
            if other_id == belief_id:
                continue
            if belief_id in other_belief.supported_by and other_belief.state == BeliefState.ACTIVE:
                old_confidence = other_belief.confidence
                # Reduce confidence proportionally
                reduction_factor = 1.0 - (self._contradiction_penalty * 0.5)
                other_belief.confidence = max(0.0, other_belief.confidence * reduction_factor)
                other_belief.updated_at = datetime.now(timezone.utc)

                revision = BeliefRevision(
                    belief_id=other_belief.belief_id,
                    old_state=other_belief.state,
                    new_state=other_belief.state,
                    old_confidence=old_confidence,
                    new_confidence=other_belief.confidence,
                    reason=f"Supporting belief {belief_id} was retracted",
                    triggered_by=belief_id,
                )
                other_belief.revisions.append(revision)

                # Check if confidence dropped below threshold
                if other_belief.confidence < self._retraction_threshold:
                    other_belief.state = BeliefState.SUSPENDED
                    revision.new_state = BeliefState.SUSPENDED
                self._persist_belief(other_belief)
                changed_any = True

                logger.info(
                    "Propagated confidence reduction to belief %s: %.2f -> %.2f",
                    other_id,
                    old_confidence,
                    other_belief.confidence,
                )
        if changed_any:
            self._bump_generation()

    def revise_belief(
        self,
        belief_id: str,
        new_state: str,
        reason: str = "",
        triggered_by: Optional[str] = None,
    ) -> BeliefRevision:
        """Revise a belief's state.

        Args:
            belief_id: ID of the belief to revise.
            new_state: New state value (active, retracted, suspended, contradicted).
            reason: Reason for the revision.
            triggered_by: Optional ID of the belief that triggered this revision.

        Returns:
            The BeliefRevision record.

        Raises:
            ValueError: If belief_id is not found or new_state is invalid.
        """
        self._sync_from_store()
        belief = self._beliefs.get(belief_id)
        if belief is None:
            raise ValueError(f"Belief {belief_id} not found")

        try:
            parsed_state = BeliefState(new_state)
        except ValueError:
            raise ValueError(f"Invalid belief state: {new_state}")

        old_state = belief.state
        old_confidence = belief.confidence

        belief.state = parsed_state
        belief.updated_at = datetime.now(timezone.utc)

        # Adjust confidence based on state
        if parsed_state == BeliefState.RETRACTED:
            belief.confidence = 0.0
        elif parsed_state == BeliefState.SUSPENDED:
            belief.confidence = min(belief.confidence, self._retraction_threshold)

        revision = BeliefRevision(
            belief_id=belief_id,
            old_state=old_state,
            new_state=parsed_state,
            old_confidence=old_confidence,
            new_confidence=belief.confidence,
            reason=reason,
            triggered_by=triggered_by,
        )
        belief.revisions.append(revision)

        # Propagate only on a state change; repeated requests still record a revision.
        if old_state != parsed_state and parsed_state in (
            BeliefState.RETRACTED,
            BeliefState.SUSPENDED,
        ):
            self.propagate_confidence(belief_id)

        logger.info("Revised belief %s: %s -> %s", belief_id, old_state.value, parsed_state.value)
        self._persist_belief(belief)
        self._bump_generation()
        return revision

    def resolve_contradiction(
        self,
        link_id: str,
        winning_belief_id: str,
        strategy: str = "manual",
    ) -> ContradictionLink:
        """Resolve a contradiction by choosing a winning belief.

        The losing belief is retracted.

        Args:
            link_id: ID of the ContradictionLink to resolve.
            winning_belief_id: ID of the belief that should remain ACTIVE.
            strategy: Description of the resolution strategy used.

        Returns:
            The updated ContradictionLink.

        Raises:
            ValueError: If link_id or winning_belief_id is not found.
        """
        self._sync_from_store()
        link = self._contradictions.get(link_id)
        if link is None:
            raise ValueError(f"Contradiction link {link_id} not found")

        if winning_belief_id not in (link.belief_a_id, link.belief_b_id):
            raise ValueError(
                f"Winning belief {winning_belief_id} is not part of contradiction {link_id}"
            )

        # Determine loser
        loser_id = link.belief_b_id if winning_belief_id == link.belief_a_id else link.belief_a_id

        # Retract the loser
        self.revise_belief(
            loser_id,
            new_state="retracted",
            reason=f"Lost contradiction resolution (strategy={strategy})",
            triggered_by=winning_belief_id,
        )

        # Restore winner confidence if it was penalized
        winner = self._beliefs.get(winning_belief_id)
        if winner and winner.state == BeliefState.CONTRADICTED:
            winner.state = BeliefState.ACTIVE
            winner.confidence = min(1.0, winner.confidence / (1.0 - self._contradiction_penalty))
            winner.updated_at = datetime.now(timezone.utc)

        link.resolved = True
        link.resolution_strategy = strategy
        self._persist_link(link)
        if winner is not None:
            self._persist_belief(winner)
        self._bump_generation()
        return link

    def get_user_beliefs(
        self, user_id: str, state: Optional[BeliefState] = None
    ) -> list[BeliefRecord]:
        """Return a user's belief records, optionally filtered by state."""
        self._sync_from_store()
        beliefs = [
            self._beliefs[belief_id]
            for belief_id in self._user_beliefs.get(user_id, [])
            if belief_id in self._beliefs
        ]
        if state is not None:
            beliefs = [belief for belief in beliefs if belief.state == state]
        return beliefs

    def get_inactive_ids_among(self, memory_ids: list[str]) -> set[str]:
        """Return the subset of candidate memories whose belief is not active."""
        self._sync_from_store()
        wanted = {str(mid) for mid in memory_ids}
        inactive: set[str] = set()
        for memory_id in wanted:
            belief_id = self._beliefs_by_memory.get(memory_id)
            if belief_id is None:
                continue
            belief = self._beliefs.get(belief_id)
            if belief is not None and belief.state != BeliefState.ACTIVE:
                inactive.add(memory_id)
        return inactive

    def get_inactive_memory_ids(self, user_id: str) -> set[str]:
        """Return memory IDs whose beliefs are retracted/suspended/contradicted."""
        return {
            belief.memory_id
            for belief in self.get_user_beliefs(user_id)
            if belief.state != BeliefState.ACTIVE
        }

    def update_memory_belief(
        self,
        memory_id: str,
        *,
        text: Optional[str] = None,
        confidence: Optional[float] = None,
        user_id: Optional[str] = None,
        reason: str = "memory_updated",
    ) -> Optional[BeliefRecord]:
        """Update the belief attached to a memory after an in-place edit."""
        self._sync_from_store()
        belief = self.get_belief_by_memory(memory_id)
        if belief is None:
            return None
        if user_id is not None and belief.user_id != user_id:
            return None
        old_state = belief.state
        old_confidence = belief.confidence
        if text is not None:
            belief.text = text
        if confidence is not None:
            belief.confidence = min(max(confidence, 0.0), 1.0)
        belief.updated_at = datetime.now(timezone.utc)
        if old_confidence != belief.confidence or text is not None:
            belief.revisions.append(
                BeliefRevision(
                    belief_id=belief.belief_id,
                    old_state=old_state,
                    new_state=belief.state,
                    old_confidence=old_confidence,
                    new_confidence=belief.confidence,
                    reason=reason,
                )
            )
        self._persist_belief(belief)
        self._bump_generation()
        return belief

    def forget_memory(self, memory_id: str, reason: str = "memory_deleted") -> bool:
        """Purge all belief records and links attached to one memory.

        Removes duplicate/orphaned records for the same memory, scrubs its ID
        from dependent justifications, and propagates lost support exactly as
        for retraction so content/evidence cannot outlive a forgotten memory.
        """
        self._sync_from_store()
        removed = self._remove_beliefs_for_memory(memory_id, scrub_sources=True)
        if removed:
            logger.info(
                "Forgot %d belief record(s) for memory %s (reason=%s)",
                len(removed),
                memory_id,
                reason,
            )
            return True
        return False

    def get_contradictions(
        self,
        user_id: str,
        include_resolved: bool = False,
    ) -> list[ContradictionLink]:
        """Get all contradictions for a user's beliefs.

        Args:
            user_id: The user whose contradictions to retrieve.
            include_resolved: Whether to include already-resolved contradictions.

        Returns:
            List of ContradictionLink objects.
        """
        self._sync_from_store()
        user_belief_ids = set(self._user_beliefs.get(user_id, []))
        result: list[ContradictionLink] = []

        for link in self._contradictions.values():
            if link.belief_a_id in user_belief_ids or link.belief_b_id in user_belief_ids:
                if include_resolved or not link.resolved:
                    result.append(link)

        return result

    def get_contradiction(self, link_id: str) -> Optional[ContradictionLink]:
        """Get a contradiction link by ID."""
        return self._contradictions.get(link_id)

    def get_belief_history(self, belief_id: str) -> list[BeliefRevision]:
        """Get the revision history for a belief.

        Args:
            belief_id: ID of the belief.

        Returns:
            List of BeliefRevision records in chronological order.

        Raises:
            ValueError: If belief_id is not found.
        """
        belief = self._beliefs.get(belief_id)
        if belief is None:
            raise ValueError(f"Belief {belief_id} not found")
        return list(belief.revisions)
