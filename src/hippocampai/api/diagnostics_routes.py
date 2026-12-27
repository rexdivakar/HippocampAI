"""Admin diagnostics routes: backend capability matrix without secrets."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from hippocampai.api.middleware import require_admin
from hippocampai.config import get_config

router = APIRouter(
    prefix="/api/diagnostics",
    tags=["diagnostics"],
    dependencies=[Depends(require_admin)],
)


@router.get("/capabilities")
async def get_capabilities(request: Request) -> dict[str, Any]:
    """Return a safe capability matrix for configured runtime backends.

    Never includes API keys, passwords, connection credentials, or memory
    contents. Used by operators/frontends to know which optional backends and
    hardening features are active.
    """
    config = get_config()
    state = request.app.state
    background = getattr(state, "background_tasks", None)
    return {
        "deployment_profile": getattr(state, "deployment_profile", config.deployment_profile),
        "database": {
            "type": config.db_type,
            "shared_required": config.db_type == "postgres",
            "mutation_coordination": bool(config.enable_mutation_coordination),
            "lifecycle_state": getattr(state, "lifecycle_store", None) is not None,
        },
        "cache": {
            "configured_backend": config.cache_backend,
            "active_backend": getattr(state, "cache_backend", config.cache_backend),
            "max_entries": config.local_cache_max_entries,
            "max_bytes": config.local_cache_max_bytes,
        },
        "jobs": {
            "backend": config.jobs_backend,
            "durable": config.jobs_backend in {"sqlite", "postgres"},
            "sqlite_path": config.jobs_sqlite_path,
            "poll_seconds": config.jobs_poll_seconds,
            "lease_seconds": config.jobs_lease_seconds,
            "max_concurrency": config.jobs_max_concurrency,
            "retention_days": config.jobs_retention_days,
            "prune_interval_seconds": config.jobs_prune_interval_seconds,
            "reconciliation_interval_seconds": config.reconciliation_interval_seconds,
            "retention_policy_interval_seconds": config.retention_policy_interval_seconds,
            "background_manager_attached": background is not None,
        },
        "llm": {
            "provider": config.llm_provider,
            "model": config.llm_model,
            "cloud_allowed": config.allow_cloud,
            "fallback_provider": config.llm_fallback_provider,
            "fallback_model": config.llm_fallback_model,
            "circuit_breaker_enabled": config.llm_circuit_breaker_enabled,
            "cost_estimation_enabled": config.llm_cost_estimation_enabled,
            "request_timeout_seconds": config.llm_request_timeout_seconds,
            "stream_timeout_seconds": config.llm_stream_timeout_seconds,
            "embedding_provider": config.embedding_provider,
            "embedding_model": config.embed_model,
        },
        "retrieval": {
            "top_k_qdrant": config.top_k_qdrant,
            "top_k_final": config.top_k_final,
            "max_per_session": config.retrieval_max_per_session,
            "max_per_type": config.retrieval_max_per_type,
        },
        "security": {
            "max_request_body_bytes": config.max_request_body_bytes,
            "login_max_attempts": config.auth_login_max_attempts,
            "login_window_seconds": config.auth_login_window_seconds,
        },
        "features": {
            "auth_enabled": bool(getattr(state, "user_auth_enabled", False)),
            "prometheus": getattr(state, "prometheus_enabled", False),
            "graph_retrieval": bool(getattr(config, "enable_graph_retrieval", False)),
            "truth_maintenance": bool(getattr(config, "enable_truth_maintenance", False)),
        },
    }
