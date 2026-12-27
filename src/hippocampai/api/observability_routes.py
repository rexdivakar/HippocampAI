"""Observability overview routes for operational and non-admin dashboards."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from hippocampai.api.async_app import get_service
from hippocampai.api.tenant_scope import authenticated_owner, require_owner
from hippocampai.config import get_config
from hippocampai.models.memory import Memory
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.utils.time import parse_iso_datetime

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/observability", tags=["observability"])


def _safe_consistency_status(service: MemoryManagementService) -> dict[str, Any]:
    """Return consistency counters without internal database paths."""
    try:
        status = service.consistency_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Observability consistency status failed: %s", exc)
        return {"enabled": False, "error": "unavailable"}
    if not isinstance(status, dict):
        return {"enabled": False}
    allowed = {
        "enabled",
        "backend",
        "operations_by_status",
        "pending_operations",
        "tombstones",
        "entity_versions",
    }
    return {key: value for key, value in status.items() if key in allowed}


def _tenant_memory_overview(service: MemoryManagementService, user_id: str) -> dict[str, Any]:
    """Aggregate tenant-scoped memory counts, size and 30-day creation history."""
    now = datetime.now(timezone.utc)
    today = now.date()
    start_day = today - timedelta(days=29)
    day_counts: dict[str, int] = {
        (start_day + timedelta(days=offset)).isoformat(): 0 for offset in range(30)
    }
    by_type: dict[str, dict[str, int]] = {}
    totals = {
        "total_memories": 0,
        "active_memories": 0,
        "archived_memories": 0,
        "deleted_memories": 0,
        "quarantined_memories": 0,
        "total_characters": 0,
        "total_estimated_tokens": 0,
        "storage_bytes": 0,
    }
    errors: list[str] = []

    for collection in (service.qdrant.collection_facts, service.qdrant.collection_prefs):
        try:
            points = service.qdrant.scroll_all(
                collection_name=collection,
                filters={"user_id": user_id},
                page_size=1000,
            )
        except Exception as exc:  # noqa: BLE001 - keep partial overview usable
            logger.warning("Observability scan failed for collection %s: %s", collection, exc)
            errors.append(f"scan_failed:{collection}")
            continue

        for point in points:
            payload = point.get("payload") if isinstance(point, dict) else None
            if not isinstance(payload, dict):
                continue
            if payload.get("user_id") != user_id:
                continue
            totals["total_memories"] += 1
            text = str(payload.get("text") or "")
            char_count = len(text)
            token_count = Memory.estimate_tokens(text)
            totals["total_characters"] += char_count
            totals["total_estimated_tokens"] += token_count
            totals["storage_bytes"] += len(
                json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
            )

            if payload.get("is_deleted"):
                totals["deleted_memories"] += 1
            elif payload.get("is_archived"):
                totals["archived_memories"] += 1
            else:
                totals["active_memories"] += 1
            raw_metadata = payload.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            raw_trust = metadata.get("trust")
            trust = raw_trust if isinstance(raw_trust, dict) else {}
            if metadata.get("quarantined") or trust.get("quarantined"):
                totals["quarantined_memories"] += 1

            memory_type = str(payload.get("type") or "unknown")
            bucket = by_type.setdefault(memory_type, {"count": 0, "chars": 0, "tokens": 0})
            bucket["count"] += 1
            bucket["chars"] += char_count
            bucket["tokens"] += token_count

            created_raw = payload.get("created_at")
            if created_raw:
                try:
                    created = parse_iso_datetime(str(created_raw))
                except (TypeError, ValueError):
                    created = None
                if created is not None:
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    created_key = created.date().isoformat()
                    if created_key in day_counts:
                        day_counts[created_key] += 1

    total = totals["total_memories"]
    return {
        **totals,
        "avg_memory_characters": (totals["total_characters"] / total) if total else 0.0,
        "avg_memory_estimated_tokens": (totals["total_estimated_tokens"] / total) if total else 0.0,
        "by_type": by_type,
        "created_by_day": [
            {"date": day, "count": count} for day, count in sorted(day_counts.items())
        ],
        "errors": errors,
    }


@router.get("/overview")
async def get_observability_overview(
    request: Request,
    user_id: str = Query(..., min_length=1, max_length=200),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Safe runtime overview for the authenticated owner (no secrets or paths)."""
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        require_owner(actor, user_id)

    config = get_config()
    state = request.app.state
    background = getattr(state, "background_tasks", None)
    return {
        "user_id": user_id,
        "deployment_profile": getattr(state, "deployment_profile", config.deployment_profile),
        "database": {
            "type": config.db_type,
            "mutation_coordination": bool(config.enable_mutation_coordination),
            "lifecycle_state": getattr(state, "lifecycle_store", None) is not None,
        },
        "cache": {
            "backend": getattr(state, "cache_backend", config.cache_backend),
            "max_entries": config.local_cache_max_entries,
            "max_bytes": config.local_cache_max_bytes,
        },
        "jobs": {
            "backend": config.jobs_backend,
            "durable": config.jobs_backend in {"sqlite", "postgres"},
            "poll_seconds": config.jobs_poll_seconds,
            "lease_seconds": config.jobs_lease_seconds,
            "max_concurrency": config.jobs_max_concurrency,
            "background_manager_attached": background is not None,
        },
        "llm": {
            "provider": config.llm_provider,
            "model": config.llm_model,
            "fallback_provider": config.llm_fallback_provider,
            "fallback_model": config.llm_fallback_model,
            "cloud_allowed": config.allow_cloud,
            "circuit_breaker_enabled": config.llm_circuit_breaker_enabled,
            "cost_estimation_enabled": config.llm_cost_estimation_enabled,
        },
        "retrieval": {
            "top_k_qdrant": config.top_k_qdrant,
            "top_k_final": config.top_k_final,
            "max_per_session": config.retrieval_max_per_session,
            "max_per_type": config.retrieval_max_per_type,
            "search_workers": config.retrieval_search_workers,
        },
        "features": {
            "auth_enabled": bool(getattr(state, "user_auth_enabled", False)),
            "prometheus": getattr(state, "prometheus_enabled", False),
            "graph_retrieval": bool(getattr(config, "enable_graph_retrieval", False)),
            "truth_maintenance": bool(getattr(config, "enable_truth_maintenance", False)),
            "triggers": bool(getattr(config, "enable_triggers", False)),
            "prospective_memory": bool(getattr(config, "enable_prospective_memory", False)),
        },
        "consistency": _safe_consistency_status(service),
        "tenant": _tenant_memory_overview(service, user_id),
    }
