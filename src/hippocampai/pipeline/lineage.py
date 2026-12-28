"""Source-linked lineage invalidation for derived memories."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_REFERENCE_LIST_KEYS = (
    "parent_memory_ids",
    "ancestor_memory_ids",
    "child_memory_ids",
    "consolidated_from",
    "consolidation_source_memory_ids",
    "source_memory_ids",
    "derived_from",
    "source_ids",
)


def _remove_reference_key(metadata: dict[str, Any], key: str, source_id: str) -> bool:
    values = metadata.get(key)
    if not isinstance(values, list):
        return False
    filtered = [str(value) for value in values if str(value) != str(source_id)]
    if filtered == [str(value) for value in values]:
        return False
    metadata[key] = filtered
    return True


def invalidate_derived_memories(
    index: Any,
    user_id: str,
    source_memory_id: str,
    *,
    collections: list[str],
    get_point: Callable[[str, str], Optional[dict[str, Any]]],
    update_point: Callable[[str, str, dict[str, Any]], bool],
    delete_point: Optional[Callable[[str, str], Any]] = None,
    cache_payload: Optional[Callable[[str, dict[str, Any]], Any]] = None,
    delete_when_invalid: bool = False,
    exempt_derived_ids: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Mark derived memories stale/invalid when a source is updated or deleted.

    Uses the reverse provenance index (never a corpus scan). Derived records
    lose the invalidated source id from their metadata; if no evidence sources
    remain they are marked ``lineage_invalid`` and hidden from retrieval (or
    deleted when ``delete_when_invalid=True`` for hard forgetting).
    """
    from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

    children = index.children_of(user_id, source_memory_id)
    result: dict[str, Any] = {
        "checked": len(children),
        "stale": [],
        "invalid": [],
        "deleted": [],
        "updated_payloads": {},
    }
    if not children or not user_id or not source_memory_id:
        return result

    exempt = {str(item) for item in (exempt_derived_ids or set())}
    for child_id in children:
        if str(child_id) == str(source_memory_id) or str(child_id) in exempt:
            continue
        collection_name = ""
        point: Optional[dict[str, Any]] = None
        for collection in collections:
            candidate = get_point(collection, str(child_id))
            if candidate:
                collection_name = collection
                point = candidate
                break
        if point is None:
            continue
        payload = dict(point.get("payload") or {})
        metadata = dict(payload.get("metadata") or {})
        strong_evidence = bool(
            metadata.get("consolidation_kind")
            or metadata.get("consolidated_from")
            or metadata.get("consolidation_source_memory_ids")
            or metadata.get("source_memory_ids")
            or metadata.get("derived_from")
            or metadata.get("source_ids")
            or metadata.get("evidence_texts")
        )

        changed = ProvenanceTracker.scrub_forgotten_references(metadata, [source_memory_id])
        for key in _REFERENCE_LIST_KEYS:
            if _remove_reference_key(metadata, key, source_memory_id):
                changed = True
        if not changed:
            continue

        remaining = index.referenced_ids(str(child_id), metadata)
        if delete_when_invalid:
            # Hard forgetting must leave no identifier references behind.
            metadata.pop("invalidated_sources", None)
            metadata["invalidated_source_count"] = int(
                metadata.get("invalidated_source_count") or 0
            ) + 1
        else:
            invalidated = list(metadata.get("invalidated_sources") or [])
            if source_memory_id not in invalidated:
                invalidated.append(str(source_memory_id))
            metadata["invalidated_sources"] = invalidated
        confidence = payload.get("confidence")
        if isinstance(confidence, (int, float)):
            payload["confidence"] = round(max(0.0, float(confidence) * 0.7), 6)
        invalid = bool(strong_evidence and not remaining)
        if delete_when_invalid and metadata.get("evidence_texts"):
            # Verbatim source text cannot be safely rewritten; hard forgetting
            # one source must delete the derived record rather than retain the
            # forgotten text alongside surviving sources.
            invalid = True
            metadata.pop("evidence_texts", None)
        status = "invalid" if invalid else "stale"
        metadata["lineage_status"] = status
        metadata["lineage_invalid"] = invalid
        metadata["lineage_updated_at"] = datetime.now(timezone.utc).isoformat()
        payload["metadata"] = metadata

        if invalid and delete_when_invalid and delete_point is not None:
            delete_point(collection_name, str(child_id))
            try:
                index.remove_memory(str(child_id), user_id)
            except Exception:  # noqa: BLE001
                pass
            result["invalid"].append(str(child_id))
            result["deleted"].append(str(child_id))
            continue

        if update_point(collection_name, str(child_id), payload):
            try:
                index.record_memory(str(child_id), user_id, metadata)
            except Exception:  # noqa: BLE001
                logger.debug("Lineage index refresh failed for %s", child_id)
            if cache_payload is not None:
                try:
                    cache_payload(str(child_id), payload)
                except Exception:  # noqa: BLE001
                    pass
            result["updated_payloads"][str(child_id)] = payload
            if invalid:
                result["invalid"].append(str(child_id))
            else:
                result["stale"].append(str(child_id))
    return result
