"""Staged deletion workflows, reverse provenance references and deletion modes.

Hard forgetting is a durable, retryable workflow rather than a single best-effort
call. Each stage is persisted (without memory content) in the lifecycle state
store; failures can be resumed from the last completed stage across restarts.

The reverse provenance index maps a parent memory ID to child records that refer
to it, replacing full-corpus Qdrant scans on every deletion.
"""

from __future__ import annotations

import inspect
import json
import logging
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from hippocampai.consistency.lifecycle_store import LifecycleStateStore

logger = logging.getLogger(__name__)

DELETION_STAGES: tuple[str, ...] = (
    "visibility_revoked",
    "vector_deleted",
    "lexical_index_deleted",
    "lifecycle_artifacts_cleaned",
    "mutation_snapshots_scrubbed",
    "cache_invalidated",
    "backup_implications_recorded",
    "verified",
)

DELETION_WORKFLOW_NAMESPACE = "deletion_workflow"
PROVENANCE_FORWARD_NAMESPACE = "provenance_forward"
PROVENANCE_REVERSE_NAMESPACE = "provenance_reverse"


class DeletionMode(str, Enum):
    """Distinct lifecycle removal/hiding semantics."""

    LOGICAL = "logical_delete"
    RETRACTION = "retraction"
    EXPIRATION = "expiration"
    QUARANTINE = "quarantine"
    DELETION = "deleted"
    HARD_FORGET = "hard_forgotten"

    @classmethod
    def from_reason(cls, reason: str) -> "DeletionMode":
        mapping = {
            "logical": cls.LOGICAL,
            "logical_delete": cls.LOGICAL,
            "retraction": cls.RETRACTION,
            "retracted": cls.RETRACTION,
            "expiration": cls.EXPIRATION,
            "expired": cls.EXPIRATION,
            "quarantine": cls.QUARANTINE,
            "quarantined": cls.QUARANTINE,
            "hard": cls.HARD_FORGET,
            "hard_forgotten": cls.HARD_FORGET,
            "forget": cls.HARD_FORGET,
        }
        return mapping.get(str(reason).lower(), cls.DELETION)


class DeletionWorkflowError(RuntimeError):
    """A staged deletion failed and can be resumed from the recorded stage."""

    def __init__(self, memory_id: str, stage: str, error: Exception, state: dict[str, Any]) -> None:
        self.memory_id = memory_id
        self.stage = stage
        self.error = error
        self.state = state
        super().__init__(
            f"Deletion workflow for {memory_id} failed at stage {stage}: {type(error).__name__}"
        )


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _StateBackedStore:
    """Thin wrapper over LifecycleStateStore with an in-memory fallback."""

    def __init__(self, state_store: Optional[LifecycleStateStore]) -> None:
        self._state_store = state_store
        self._fallback: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.RLock()

    def get(self, namespace: str, key: str) -> Optional[dict[str, Any]]:
        if self._state_store is not None:
            try:
                value = self._state_store.get(namespace, key)
                return dict(value) if isinstance(value, dict) else None
            except Exception as exc:  # noqa: BLE001
                logger.debug("State read failed %s/%s: %s", namespace, key, exc)
        with self._lock:
            value = self._fallback.get((namespace, key))
            return json.loads(json.dumps(value)) if value is not None else None

    def update(
        self,
        namespace: str,
        key: str,
        mutator: Callable[[Optional[dict[str, Any]]], dict[str, Any]],
        *,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if self._state_store is not None:
            return self._state_store.update(namespace, key, mutator, user_id=user_id)
        with self._lock:
            existing = self._fallback.get((namespace, key))
            updated = mutator(json.loads(json.dumps(existing)) if existing is not None else None)
            self._fallback[(namespace, key)] = json.loads(json.dumps(updated))
            return dict(updated)

    def delete(self, namespace: str, key: str) -> bool:
        if self._state_store is not None:
            try:
                return self._state_store.delete(namespace, key)
            except Exception as exc:  # noqa: BLE001
                logger.debug("State delete failed %s/%s: %s", namespace, key, exc)
        with self._lock:
            return self._fallback.pop((namespace, key), None) is not None


class DeletionWorkflowStore:
    """Durable content-free state for staged deletions."""

    def __init__(self, lifecycle_store: Optional[LifecycleStateStore]) -> None:
        self._state = _StateBackedStore(lifecycle_store)

    def status(self, memory_id: str) -> Optional[dict[str, Any]]:
        return self._state.get(DELETION_WORKFLOW_NAMESPACE, memory_id)

    def update(
        self,
        memory_id: str,
        mutator: Callable[[Optional[dict[str, Any]]], dict[str, Any]],
        *,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        return self._state.update(DELETION_WORKFLOW_NAMESPACE, memory_id, mutator, user_id=user_id)

    def scrub_metadata(self, memory_id: str) -> dict[str, Any]:
        """Ensure workflow state remains content-free after hard forgetting."""

        def _scrub(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            state = dict(existing or {})
            state["content_scrubbed"] = True
            # Remove free-form error text; keep error_type only.
            for stage in state.get("stages", {}).values():
                if isinstance(stage, dict) and stage.get("last_error"):
                    stage["last_error"] = "content_scrubbed"
            return state

        return self.update(memory_id, _scrub)

    def run(
        self,
        memory_id: str,
        *,
        user_id: Optional[str],
        mode: DeletionMode,
        handlers: dict[str, Callable[[], Any]],
        metadata: Optional[dict[str, Any]] = None,
        backup_implications: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run or resume all stages in order, persisting content-free progress."""
        safe_metadata = {
            key: value
            for key, value in (metadata or {}).items()
            if key in {"collection", "session_id", "reason", "memory_type"}
        }

        def _init(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            now = _utcnow_iso()
            state = dict(existing or {})
            if not state:
                state = {
                    "memory_id": memory_id,
                    "user_id": user_id,
                    "mode": mode.value,
                    "status": "in_progress",
                    "stages": {
                        stage: {
                            "status": "pending",
                            "attempts": 0,
                            "updated_at": now,
                        }
                        for stage in DELETION_STAGES
                    },
                    "created_at": now,
                }
            state["updated_at"] = now
            state["user_id"] = user_id or state.get("user_id")
            state["mode"] = mode.value
            state.update(safe_metadata)
            if backup_implications is not None:
                state["backup_implications"] = backup_implications
            return state

        state = self.update(memory_id, _init, user_id=user_id)
        for stage in DELETION_STAGES:
            current = self.status(memory_id) or state
            stage_state = current.setdefault("stages", {}).get(stage, {})
            if stage_state.get("status") == "completed":
                continue
            handler = handlers.get(stage)
            started = time.perf_counter()
            try:
                outcome = handler() if handler is not None else {"skipped": True}
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                safe_outcome: dict[str, Any] = {}
                if isinstance(outcome, dict):
                    for key, value in outcome.items():
                        if isinstance(value, (str, int, float, bool, type(None))):
                            safe_outcome[key] = value
                        elif isinstance(value, list) and all(
                            isinstance(item, (str, int, float, bool, type(None))) for item in value
                        ):
                            safe_outcome[key] = value
                else:
                    safe_outcome = {"ok": True}

                def _complete(
                    existing: Optional[dict[str, Any]],
                    _stage: str = stage,
                    _out: dict[str, Any] = safe_outcome,
                    _dur: float = duration_ms,
                ) -> dict[str, Any]:
                    now = _utcnow_iso()
                    doc = dict(existing or {})
                    doc.setdefault("stages", {})
                    previous = doc["stages"].get(_stage, {})
                    doc["stages"][_stage] = {
                        "status": "completed",
                        "attempts": int(previous.get("attempts", 0)),
                        "duration_ms": _dur,
                        "updated_at": now,
                        "result": _out,
                    }
                    doc["updated_at"] = now
                    return doc

                state = self.update(memory_id, _complete, user_id=user_id)
            except Exception as exc:  # noqa: BLE001
                error_type = type(exc).__name__

                def _fail(
                    existing: Optional[dict[str, Any]],
                    _stage: str = stage,
                    _etype: str = error_type,
                ) -> dict[str, Any]:
                    now = _utcnow_iso()
                    doc = dict(existing or {})
                    doc.setdefault("stages", {})
                    previous = doc["stages"].get(_stage, {})
                    doc["stages"][_stage] = {
                        "status": "failed",
                        "attempts": int(previous.get("attempts", 0)) + 1,
                        "error_type": _etype,
                        "last_error": "content_free_failure",
                        "updated_at": now,
                    }
                    doc["status"] = "failed"
                    doc["updated_at"] = now
                    doc["failed_stage"] = _stage
                    return doc

                state = self.update(memory_id, _fail, user_id=user_id)
                raise DeletionWorkflowError(memory_id, stage, exc, state) from exc

        def _finish(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            now = _utcnow_iso()
            doc = dict(existing or {})
            doc["status"] = "completed"
            doc["verified"] = True
            doc["completed_at"] = now
            doc["updated_at"] = now
            doc.pop("failed_stage", None)
            return doc

        state = self.update(memory_id, _finish, user_id=user_id)
        return state

    async def run_async(
        self,
        memory_id: str,
        *,
        user_id: Optional[str],
        mode: DeletionMode,
        handlers: dict[str, Callable[[], Any]],
        metadata: Optional[dict[str, Any]] = None,
        backup_implications: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Async variant of :meth:`run` supporting awaitable stage handlers."""
        safe_metadata = {
            key: value
            for key, value in (metadata or {}).items()
            if key in {"collection", "session_id", "reason", "memory_type"}
        }

        def _init(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            now = _utcnow_iso()
            state = dict(existing or {})
            if not state:
                state = {
                    "memory_id": memory_id,
                    "user_id": user_id,
                    "mode": mode.value,
                    "status": "in_progress",
                    "stages": {
                        stage: {"status": "pending", "attempts": 0, "updated_at": now}
                        for stage in DELETION_STAGES
                    },
                    "created_at": now,
                }
            state["updated_at"] = now
            state["user_id"] = user_id or state.get("user_id")
            state["mode"] = mode.value
            state.update(safe_metadata)
            if backup_implications is not None:
                state["backup_implications"] = backup_implications
            return state

        state = self.update(memory_id, _init, user_id=user_id)
        for stage in DELETION_STAGES:
            current = self.status(memory_id) or state
            stage_state = current.setdefault("stages", {}).get(stage, {})
            if stage_state.get("status") == "completed":
                continue
            handler = handlers.get(stage)
            started = time.perf_counter()
            try:
                outcome = handler() if handler is not None else {"skipped": True}
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                safe_outcome: dict[str, Any] = {}
                if isinstance(outcome, dict):
                    for key, value in outcome.items():
                        if isinstance(value, (str, int, float, bool, type(None))):
                            safe_outcome[key] = value
                        elif isinstance(value, list) and all(
                            isinstance(item, (str, int, float, bool, type(None))) for item in value
                        ):
                            safe_outcome[key] = value
                else:
                    safe_outcome = {"ok": True}

                def _complete(
                    existing: Optional[dict[str, Any]],
                    _stage: str = stage,
                    _out: dict[str, Any] = safe_outcome,
                    _dur: float = duration_ms,
                ) -> dict[str, Any]:
                    now = _utcnow_iso()
                    doc = dict(existing or {})
                    doc.setdefault("stages", {})
                    previous = doc["stages"].get(_stage, {})
                    doc["stages"][_stage] = {
                        "status": "completed",
                        "attempts": int(previous.get("attempts", 0)),
                        "duration_ms": _dur,
                        "updated_at": now,
                        "result": _out,
                    }
                    doc["updated_at"] = now
                    return doc

                state = self.update(memory_id, _complete, user_id=user_id)
            except Exception as exc:  # noqa: BLE001
                error_type = type(exc).__name__

                def _fail(
                    existing: Optional[dict[str, Any]],
                    _stage: str = stage,
                    _etype: str = error_type,
                ) -> dict[str, Any]:
                    now = _utcnow_iso()
                    doc = dict(existing or {})
                    doc.setdefault("stages", {})
                    previous = doc["stages"].get(_stage, {})
                    doc["stages"][_stage] = {
                        "status": "failed",
                        "attempts": int(previous.get("attempts", 0)) + 1,
                        "error_type": _etype,
                        "last_error": "content_free_failure",
                        "updated_at": now,
                    }
                    doc["status"] = "failed"
                    doc["updated_at"] = now
                    doc["failed_stage"] = _stage
                    return doc

                state = self.update(memory_id, _fail, user_id=user_id)
                raise DeletionWorkflowError(memory_id, stage, exc, state) from exc

        def _finish(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            now = _utcnow_iso()
            doc = dict(existing or {})
            doc["status"] = "completed"
            doc["verified"] = True
            doc["completed_at"] = now
            doc["updated_at"] = now
            doc.pop("failed_stage", None)
            return doc

        state = self.update(memory_id, _finish, user_id=user_id)
        return state


class ProvenanceReferenceIndex:
    """Indexed reverse references for lineage metadata (no full-corpus scans)."""

    def __init__(self, lifecycle_store: Optional[LifecycleStateStore]) -> None:
        self._state = _StateBackedStore(lifecycle_store)
        self._lock = threading.RLock()

    @staticmethod
    def referenced_ids(memory_id: str, metadata: dict[str, Any]) -> set[str]:
        refs: set[str] = set()
        for key in (
            "parent_memory_ids",
            "ancestor_memory_ids",
            "child_memory_ids",
            "consolidated_from",
            "consolidation_source_memory_ids",
            "source_memory_ids",
            "derived_from",
            "source_ids",
        ):
            values = metadata.get(key)
            if isinstance(values, list):
                refs.update(str(value) for value in values if value)
        lineage = metadata.get("lineage")
        if isinstance(lineage, dict):
            for key in ("parent_memory_ids", "ancestor_memory_ids", "child_memory_ids"):
                values = lineage.get(key)
                if isinstance(values, list):
                    refs.update(str(value) for value in values if value)
            for citation in lineage.get("citations") or []:
                if isinstance(citation, dict) and citation.get("source_id"):
                    if citation.get("source_type") in (None, "memory", "memory_record"):
                        refs.add(str(citation["source_id"]))
            for transformation in lineage.get("transformations") or []:
                if not isinstance(transformation, dict):
                    continue
                for key in ("parent_memory_ids", "parent_ids"):
                    values = transformation.get(key)
                    if isinstance(values, list):
                        refs.update(str(value) for value in values if value)
        refs.discard(str(memory_id))
        return refs

    @staticmethod
    def _vector_index_key(owner: str) -> str:
        return f"{owner}:__index__"

    @staticmethod
    def _forward_key(memory_id: str) -> str:
        return memory_id

    @staticmethod
    def _reverse_key(owner: str, parent_id: str) -> str:
        return f"{owner}:{parent_id}"

    def record_memory(
        self, memory_id: str, user_id: str, metadata: dict[str, Any]
    ) -> dict[str, list[str]]:
        """Update forward/reverse references when a memory is created or updated."""
        new_refs = sorted(self.referenced_ids(memory_id, metadata))
        old = self._state.get(PROVENANCE_FORWARD_NAMESPACE, self._forward_key(memory_id)) or {}
        old_refs = [str(ref) for ref in old.get("parents", [])]
        added = sorted(set(new_refs) - set(old_refs))
        removed = sorted(set(old_refs) - set(new_refs))

        for parent_id in removed:
            self._update_reverse(
                user_id, parent_id, lambda children: [c for c in children if c != memory_id]
            )
        for parent_id in added:
            self._update_reverse(
                user_id, parent_id, lambda children: sorted(set(children) | {memory_id})
            )

        def _save_forward(_existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            return {"memory_id": memory_id, "user_id": user_id, "parents": new_refs}

        self._state.update(
            PROVENANCE_FORWARD_NAMESPACE,
            self._forward_key(memory_id),
            _save_forward,
            user_id=user_id,
        )

        def _update_index(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            doc = dict(existing or {"user_id": user_id, "parents": []})
            parents = set(str(item) for item in doc.get("parents", []))
            parents.update(new_refs)
            parents.difference_update(removed)
            doc["parents"] = sorted(parents)
            doc["user_id"] = user_id
            return doc

        self._state.update(
            PROVENANCE_REVERSE_NAMESPACE,
            self._vector_index_key(user_id),
            _update_index,
            user_id=user_id,
        )
        return {"added": added, "removed": removed}

    def _update_reverse(
        self, user_id: str, parent_id: str, mutator: Callable[[list[str]], list[str]]
    ) -> None:
        key = self._reverse_key(user_id, parent_id)

        def _update(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
            doc = dict(existing or {"user_id": user_id, "parent_id": parent_id, "children": []})
            children = mutator(sorted(str(c) for c in doc.get("children", [])))
            doc["children"] = children
            doc["user_id"] = user_id
            doc["parent_id"] = parent_id
            return doc

        self._state.update(PROVENANCE_REVERSE_NAMESPACE, key, _update, user_id=user_id)

    def memory_exists(self, memory_id: str) -> bool:
        return (
            self._state.get(PROVENANCE_FORWARD_NAMESPACE, self._forward_key(memory_id)) is not None
        )

    def children_of(self, user_id: str, parent_id: str) -> list[str]:
        doc = self._state.get(PROVENANCE_REVERSE_NAMESPACE, self._reverse_key(user_id, parent_id))
        if not isinstance(doc, dict):
            return []
        return [str(item) for item in doc.get("children", [])]

    def remove_memory(self, memory_id: str, user_id: str) -> dict[str, Any]:
        """Remove a forgotten memory's references from both directions."""
        forward = self._state.get(PROVENANCE_FORWARD_NAMESPACE, self._forward_key(memory_id)) or {}
        target_children = self.children_of(user_id, memory_id)
        for parent_id in forward.get("parents", []):
            self._reverse_key(user_id, str(parent_id))
            self._update_reverse(
                user_id, str(parent_id), lambda children: [c for c in children if c != memory_id]
            )
        self._state.delete(PROVENANCE_FORWARD_NAMESPACE, self._forward_key(memory_id))
        self._state.delete(PROVENANCE_REVERSE_NAMESPACE, self._reverse_key(user_id, memory_id))
        return {
            "children_to_scrub": target_children,
            "parents_unlinked": [str(ref) for ref in forward.get("parents", [])],
        }

    def scrub_child_metadata(
        self, child_memory_id: str, user_id: str, parent_id: str, metadata: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

        updated = dict(metadata)
        changed = ProvenanceTracker.scrub_forgotten_references(updated, [parent_id])
        if changed:
            # Re-record the child after parent removal so future indexes stay accurate.
            self.record_memory(child_memory_id, user_id, updated)
        return updated, changed


def scrub_registered_exports(
    lifecycle_store: Optional[LifecycleStateStore],
    client: Any,
    owner: Optional[str],
    memory_id: str,
) -> dict[str, Any]:
    """Remove forgotten memory IDs from registered export files."""
    if lifecycle_store is None or not owner:
        return {"exports_scanned": 0, "records_removed": 0, "export_errors": 0}
    from hippocampai.portability.exporter import MemoryExporter

    scanned = 0
    removed = 0
    errors = 0
    try:
        exports = lifecycle_store.list("export_paths", user_id=owner)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not list registered exports: %s", exc)
        return {"exports_scanned": 0, "records_removed": 0, "export_errors": 0}
    exporter = MemoryExporter(client)
    for registry_key, entry in exports.items():
        path = entry.get("path") if isinstance(entry, dict) else registry_key
        if not path:
            continue
        scanned += 1
        try:
            removed += int(exporter.forget_from_export(str(path), memory_ids=[memory_id]))
        except FileNotFoundError:
            try:
                lifecycle_store.delete("export_paths", registry_key)
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            errors += 1
            logger.warning("Could not scrub export %s for forgotten memory: %s", path, exc)
    return {"exports_scanned": scanned, "records_removed": removed, "export_errors": errors}
