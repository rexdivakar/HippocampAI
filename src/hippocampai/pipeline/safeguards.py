"""Safeguards for autonomous deletion and consolidation actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from hippocampai.models.memory import Memory
from hippocampai.pipeline.consolidate import is_protected_memory


@dataclass
class GuardDecision:
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


class AutonomousActionGuard:
    """Deterministic checks applied before autonomous destructive actions.

    - Protected/pinned/do-not-delete memories are never deleted or merged away.
    - Consolidation requires at least two distinct live source memories.
    - Invalidated lineage memories are excluded from consolidation evidence.
    - Deletions require an explicit non-empty reason; optional confirmation and
      per-run deletion caps bound blast radius for automated policies.
    """

    def __init__(
        self,
        *,
        max_deletions_per_run: int = 1000,
        require_confirmation: bool = False,
    ) -> None:
        self.max_deletions_per_run = max(1, int(max_deletions_per_run))
        self.require_confirmation = require_confirmation

    def check_consolidation(
        self,
        memories: Iterable[Memory],
        *,
        max_group_size: int = 100,
    ) -> GuardDecision:
        items = list(memories)
        if len(items) < 2:
            return GuardDecision(False, "insufficient_sources", {"count": len(items)})
        if len(items) > max_group_size:
            return GuardDecision(
                False, "group_too_large", {"count": len(items), "max": max_group_size}
            )
        if len({memory.id for memory in items}) != len(items):
            return GuardDecision(False, "duplicate_source_ids", {})
        protected_ids = [memory.id for memory in items if is_protected_memory(memory)]
        if protected_ids:
            return GuardDecision(
                False, "protected_memory", {"memory_ids": protected_ids}
            )
        invalid_ids = [
            memory.id
            for memory in items
            if memory.metadata.get("lineage_invalid")
            or memory.metadata.get("lineage_status") == "invalid"
        ]
        if invalid_ids:
            return GuardDecision(
                False, "invalidated_source_lineage", {"memory_ids": invalid_ids}
            )
        if len({memory.user_id for memory in items}) != 1:
            return GuardDecision(False, "cross_tenant_group", {})
        if any(not str(memory.text or "").strip() for memory in items):
            return GuardDecision(False, "empty_source_text", {})
        return GuardDecision(True, "allowed", {"count": len(items)})

    def check_deletion(
        self,
        memory: Optional[Memory],
        *,
        reason: str,
        deleted_so_far: int = 0,
        confirmation: Optional[str] = None,
        explicit_user_request: bool = True,
    ) -> GuardDecision:
        if deleted_so_far >= self.max_deletions_per_run:
            return GuardDecision(
                False,
                "deletion_budget_exhausted",
                {"deleted_so_far": deleted_so_far, "limit": self.max_deletions_per_run},
            )
        if not str(reason or "").strip():
            return GuardDecision(False, "missing_reason", {})
        if memory is None:
            return GuardDecision(False, "memory_not_found", {})
        if is_protected_memory(memory):
            return GuardDecision(
                False, "protected_memory", {"memory_id": memory.id}
            )
        if self.require_confirmation and not explicit_user_request:
            if str(confirmation or "").strip() not in {"CONFIRM", memory.id}:
                return GuardDecision(
                    False, "confirmation_required", {"memory_id": memory.id}
                )
        if self.require_confirmation and not explicit_user_request and not str(
            confirmation or ""
        ).strip():
            return GuardDecision(
                False, "confirmation_required", {"memory_id": memory.id}
            )
        return GuardDecision(
            True,
            "allowed",
            {"memory_id": memory.id, "mode": "explicit" if explicit_user_request else "autonomous"},
        )

    def trim_consolidation_groups(
        self, groups: list[list[Memory]]
    ) -> tuple[list[list[Memory]], list[dict[str, Any]]]:
        allowed: list[list[Memory]] = []
        skipped: list[dict[str, Any]] = []
        for group in groups:
            decision = self.check_consolidation(group)
            if decision.allowed:
                allowed.append(group)
            else:
                skipped.append(
                    {
                        "memory_ids": [memory.id for memory in group],
                        "reason": decision.reason,
                        **decision.details,
                    }
                )
        return allowed, skipped
