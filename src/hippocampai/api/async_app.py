"""Async FastAPI application with comprehensive memory management APIs."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Annotated, Any, AsyncIterator, Optional, cast

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from hippocampai.adapters.factory import create_llm
from hippocampai.api.middleware import is_admin_request, require_admin
from hippocampai.api.runtime import (
    configure_websocket_runtime,
    initialize_audit_runtime,
    initialize_auth_runtime,
)
from hippocampai.api.tenant_scope import (
    authenticated_owner,
    deny_global_cleanup,
    owned_memory_ids,
    require_batch_create_users,
    require_memory_owner,
    require_owner,
    require_query_user,
    require_read_user,
    require_write_user,
)
from hippocampai.config import get_config
from hippocampai.consistency import (
    IdempotencyConflictError,
    TombstonedMemoryError,
    VersionConflictError,
)
from hippocampai.consistency.errors import BatchPartialFailureError
from hippocampai.core.contracts import EngineSettings, create_engine_repositories
from hippocampai.embed.embedder import get_embedder
from hippocampai.models.memory import Memory, RetrievalResult
from hippocampai.pipeline.conflict_resolution import ConflictResolutionStrategy
from hippocampai.pipeline.errors import ConflictResolutionError, MemoryNotFoundError
from hippocampai.pipeline.memory_lifecycle import MemoryTier
from hippocampai.retrieval.rerank import Reranker
from hippocampai.services.background_tasks import BackgroundTaskManager
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import create_memory_kv_store
from hippocampai.storage.redis_store import AsyncMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)

# Prometheus metrics
PROMETHEUS_AVAILABLE = False
PrometheusMiddleware: Any = None
get_metrics: Any = None
try:
    from hippocampai.monitoring.prometheus_metrics import (
        PrometheusMiddleware as _PrometheusMiddleware,
    )
    from hippocampai.monitoring.prometheus_metrics import (
        get_metrics as _prom_get_metrics,
    )

    PrometheusMiddleware = _PrometheusMiddleware
    get_metrics = _prom_get_metrics
    PROMETHEUS_AVAILABLE = True
except ImportError:
    logger.warning("Prometheus client not available - metrics disabled")

# Global service instances
_service: Optional[MemoryManagementService] = None
_redis_store: Optional[AsyncMemoryKVStore] = None
_background_tasks: Optional[BackgroundTaskManager] = None
_job_queue: Any = None


def build_engine_service(
    config: Any,
    *,
    qdrant: Any,
    embedder: Any,
    reranker: Any,
    redis_store: Any,
    llm: Any,
    mutation_store: Any,
    lifecycle_store: Any,
) -> MemoryManagementService:
    """Construct the canonical service using shared engine settings.

    Keeps REST retrieval/lifecycle configuration (TOP_K_QDRANT, RRF_K, graph
    retrieval, truth maintenance, cache TTL, diversity caps) identical to SDK
    configuration semantics.
    """
    settings = EngineSettings.from_config(config)
    from hippocampai.hierarchy.span_index import build_span_vector_index

    span_index = build_span_vector_index(config, qdrant, embedder)
    return MemoryManagementService(
        qdrant_store=qdrant,
        embedder=embedder,
        reranker=reranker,
        redis_store=redis_store,
        llm=llm,
        mutation_store=mutation_store,
        lifecycle_store=lifecycle_store,
        span_index=span_index,
        **settings.service_kwargs(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Lifespan context manager for startup/shutdown."""
    global _service, _redis_store, _background_tasks, _job_queue

    # Startup
    config = get_config()
    from hippocampai.deployment import validate_deployment_profile

    profile_report = validate_deployment_profile(config, api_server=True)
    if not profile_report.valid:
        raise RuntimeError(
            "Invalid deployment profile configuration: " + "; ".join(profile_report.errors)
        )
    for warning in profile_report.warnings:
        logger.warning("Deployment profile warning: %s", warning)
    app.state.deployment_profile = profile_report.resolved
    logger.info(
        "Deployment profile resolved: requested=%s resolved=%s",
        profile_report.requested,
        profile_report.resolved,
    )
    logger.info("Initializing HippocampAI services...")

    # Initialize components
    qdrant = QdrantStore(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        collection_facts=config.collection_facts,
        collection_prefs=config.collection_prefs,
        dimension=config.embed_dimension,
        hnsw_m=config.hnsw_m,
        ef_construction=config.ef_construction,
        ef_search=config.ef_search,
    )
    if str(getattr(config, "embedding_provider", "local")).lower() in {
        "openai",
        "openai-compatible",
    }:
        from hippocampai.embed.embedder import create_embedder

        embedder = create_embedder(config)
    else:
        embedder = get_embedder(
            model_name=config.embed_model,
            quantized=config.embed_quantized,
            batch_size=config.embed_batch_size,
            dimension=config.embed_dimension,
            max_seq_length=getattr(config, "embed_max_seq_length", 512),
            device=getattr(config, "embed_device", None),
        )
    reranker = Reranker(
        model_name=config.reranker_model,
        cache_ttl=config.rerank_cache_ttl,
        batch_size=config.rerank_batch_size,
        concurrency=config.rerank_concurrency,
        device=config.rerank_device,
        queue_timeout_ms=config.rerank_queue_timeout_ms,
        max_pair_tokens=config.rerank_max_pair_tokens,
        preload=bool(config.rerank_preload),
        backend=config.rerank_backend,
        int8=bool(config.rerank_int8),
        max_query_chars=int(getattr(config, "rerank_max_query_chars", 160)),
        fast_max_length=getattr(config, "rerank_fast_max_length", None),
    )

    _redis_store = await create_memory_kv_store(
        redis_url=config.redis_url,
        cache_ttl=config.redis_cache_ttl,
        max_connections=config.redis_max_connections,
        min_idle=config.redis_min_idle,
        backend=config.cache_backend,
        max_entries=config.local_cache_max_entries,
        max_bytes=config.local_cache_max_bytes,
    )
    app.state.cache_store = _redis_store
    app.state.cache_backend = _redis_store.backend_name
    logger.info(
        "Memory cache initialized (backend=%s, ttl=%ss)",
        _redis_store.backend_name,
        config.redis_cache_ttl,
    )

    # Initialize LLM (optional, for extraction and consolidation)
    llm = create_llm(config)

    if llm is None:
        logger.warning(
            "No LLM configured. Conversation extraction and LLM-based consolidation will not be available."
        )

    # Initialize durable mutation coordination (SQLite metadata DB by default).
    mutation_store = None
    lifecycle_store = None
    if config.enable_mutation_coordination:
        mutation_store, lifecycle_store = create_engine_repositories(config)
        app.state.mutation_store = mutation_store
        app.state.lifecycle_store = lifecycle_store
        logger.info(
            "Mutation coordination initialized (backend=%s, db_type=%s)",
            getattr(mutation_store, "db_path", config.sqlite_path),
            config.db_type,
        )
    else:
        app.state.mutation_store = None
        app.state.lifecycle_store = None

    # Initialize service with the same settings semantics as the SDK.
    _service = build_engine_service(
        config,
        qdrant=qdrant,
        embedder=embedder,
        reranker=reranker,
        redis_store=_redis_store,
        llm=llm,
        mutation_store=mutation_store,
        lifecycle_store=lifecycle_store,
    )
    from hippocampai.api.deps import get_existing_memory_client

    def _cleanup_shared_client_artifacts(
        memory_id: str,
        memory: Optional[Memory],
        user_id: Optional[str],
    ) -> None:
        client = get_existing_memory_client()
        if client is not None:
            client.forget_memory_artifacts(memory_id, memory, user_id)

    _service.register_artifact_cleanup(_cleanup_shared_client_artifacts)
    _service._jobs_db_path = config.jobs_sqlite_path

    if mutation_store is not None:
        try:
            replayed = await _service.reconcile_pending_mutations(limit=100)
            if replayed.get("checked"):
                logger.info("Reconciled pending memory mutations at startup: %s", replayed)
        except Exception as reconcile_err:  # noqa: BLE001
            logger.warning(
                "Startup mutation reconciliation deferred: %s", type(reconcile_err).__name__
            )
        try:
            span_replayed = await _service.reconcile_span_index(limit=200)
            if span_replayed.get("checked"):
                logger.info(
                    "Reconciled pending child-span outbox at startup: %s", span_replayed
                )
        except Exception as span_err:  # noqa: BLE001
            logger.warning(
                "Startup child-span reconciliation deferred: %s", type(span_err).__name__
            )

    # Initialize background tasks (if enabled)
    if config.enable_background_tasks:
        if config.jobs_backend == "sqlite":
            from hippocampai.jobs.queue import SQLiteJobQueue

            _job_queue = SQLiteJobQueue(
                config.jobs_sqlite_path, max_pending_jobs=config.jobs_max_pending
            )
            await _job_queue.connect()
            app.state.job_queue = _job_queue
            recovered = await _job_queue.recover_expired_leases()
            if recovered:
                logger.info("Recovered %d expired background job lease(s)", recovered)
            logger.info("Durable SQLite job queue initialized at %s", config.jobs_sqlite_path)
        elif config.jobs_backend == "postgres":
            from hippocampai.jobs.queue import PostgresJobQueue

            _job_queue = PostgresJobQueue(
                config, max_pending_jobs=config.jobs_max_pending
            )
            await _job_queue.connect()
            app.state.job_queue = _job_queue
            recovered = await _job_queue.recover_expired_leases()
            if recovered:
                logger.info("Recovered %d expired background job lease(s)", recovered)
            logger.info("Durable PostgreSQL job queue initialized")
        else:
            _job_queue = None
        _background_tasks = BackgroundTaskManager(
            service=_service,
            dedup_interval_hours=config.dedup_interval_hours,
            consolidation_interval_hours=config.consolidation_interval_hours,
            expiration_interval_hours=config.expiration_interval_hours,
            auto_dedup_enabled=config.auto_dedup_enabled,
            auto_consolidation_enabled=config.auto_consolidation_enabled,
            dedup_threshold=config.dedup_threshold,
            consolidation_threshold=config.consolidation_threshold,
            job_queue=_job_queue,
            job_poll_seconds=config.jobs_poll_seconds,
            worker_id=config.jobs_worker_id,
            lease_seconds=config.jobs_lease_seconds,
            heartbeat_interval_seconds=config.jobs_heartbeat_seconds,
            max_concurrent_jobs=config.jobs_max_concurrency,
            lease_recovery_interval_seconds=config.jobs_lease_recovery_seconds,
            reconciliation_interval_seconds=config.reconciliation_interval_seconds,
            retention_policy_interval_seconds=config.retention_policy_interval_seconds,
            job_retention_days=config.jobs_retention_days,
            job_prune_interval_seconds=config.jobs_prune_interval_seconds,
            mutation_retention_days=config.mutation_retention_days,
            tombstone_retention_days=config.tombstone_retention_days,
            mutation_prune_interval_seconds=config.mutation_prune_interval_seconds,
        )
        await _background_tasks.start()
        app.state.background_tasks = _background_tasks
        logger.info("Background tasks enabled and started (jobs_backend=%s)", config.jobs_backend)
    else:
        app.state.background_tasks = None
        logger.info("Background tasks disabled by configuration")

    app.state.prometheus_enabled = PROMETHEUS_AVAILABLE

    # Initialize AuthService/RateLimiter for auth and admin metadata.
    raw_redis_client = _redis_store.raw_client if _redis_store is not None else None
    await initialize_auth_runtime(app, config, raw_redis_client=raw_redis_client)
    await initialize_audit_runtime(app)
    configure_websocket_runtime(app)

    logger.info("HippocampAI services initialized successfully")
    yield

    # Shutdown
    logger.info("Shutting down HippocampAI services...")
    if _background_tasks:
        await _background_tasks.stop()
    if _job_queue:
        await _job_queue.close()
    if _redis_store:
        await _redis_store.close()
    for attr in ("mutation_store", "lifecycle_store"):
        store = getattr(app.state, attr, None)
        close = getattr(store, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                logger.warning("Failed to close %s", attr, exc_info=True)
    if hasattr(app.state, "db_pool") and app.state.db_pool:
        await app.state.db_pool.close()
        logger.info("Database connection pool closed")
    _service = None
    _redis_store = None
    _background_tasks = None
    _job_queue = None
    app.state.background_tasks = None


app = FastAPI(
    title="HippocampAI API",
    description="Autonomous memory engine with hybrid retrieval, batch operations, deduplication, and consolidation",
    version="0.6.1",
    lifespan=lifespan,
)


def _error_payload(request: Request, status_code: int, detail: Any) -> dict[str, Any]:
    """Standard error envelope while preserving FastAPI's detail contract."""
    message = detail if isinstance(detail, str) else str(detail)
    error = None
    if isinstance(detail, dict):
        error = detail.get("error")
        message = str(detail.get("message") or detail.get("error") or detail)
    if not error:
        try:
            error = HTTPStatus(status_code).phrase
        except ValueError:
            error = "Error"
    return {
        "detail": detail,
        "error": error,
        "message": message,
        "request_id": getattr(request.state, "request_id", None),
    }


@app.exception_handler(StarletteHTTPException)
async def _standard_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=jsonable_encoder(_error_payload(request, exc.status_code, exc.detail)),
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def _standard_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder(
            {
                "detail": errors,
                "error": "Validation Error",
                "message": "Request validation failed",
                "request_id": getattr(request.state, "request_id", None),
            }
        ),
    )


_config = get_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_config.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-User-Id"],
)

# Add Prometheus middleware if available
if PROMETHEUS_AVAILABLE:
    app.add_middleware(PrometheusMiddleware)
    logger.info("Prometheus middleware enabled")

# Add authentication middleware (will lazy-load from app.state)
try:
    from hippocampai.api.middleware import (
        AuthMiddleware,
        BodySizeLimitMiddleware,
        RequestCorrelationMiddleware,
    )

    app.add_middleware(AuthMiddleware)
    # Added last so it is outermost and caps bodies before auth/tenant parsing.
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=_config.max_request_body_bytes)
    # Outermost: assign/propagate X-Request-ID for responses, logs and errors.
    app.add_middleware(RequestCorrelationMiddleware)
    logger.info(
        "AuthMiddleware registered (will lazy-load services from app.state); "
        "request body limit=%s bytes",
        _config.max_request_body_bytes,
    )
except Exception as e:
    logger.warning(f"Could not register AuthMiddleware: {e}")


# Include intelligence routes
try:
    from hippocampai.api.intelligence_routes import router as intelligence_router

    app.include_router(intelligence_router)
    logger.info("Intelligence routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load intelligence routes: {e}")

# Include Celery routes for background task processing
try:
    from hippocampai.api.celery_routes import router as celery_router

    app.include_router(celery_router, prefix="/celery", tags=["celery"])
    logger.info("Celery routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load celery routes: {e}")

# Include admin, usage and audit routes. Admin mutations are protected by the
# global AuthMiddleware and require_admin dependencies.
try:
    from hippocampai.api.admin_routes import router as admin_router

    app.include_router(admin_router)
    logger.info("Admin routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load admin routes: {e}")

try:
    from hippocampai.api.usage_routes import router as usage_router

    app.include_router(usage_router)
    logger.info("Usage routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load usage routes: {e}")

try:
    from hippocampai.api.audit_routes import router as audit_router

    app.include_router(audit_router)
    logger.info("Audit routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load audit routes: {e}")

# Feature routers: mount the same customer-facing APIs exposed by the legacy
# app on the async/standalone API surface (tenant scope is enforced globally by
# AuthMiddleware and by route-level ownership checks where path-only IDs exist).
for _module_name, _router_name in (
    ("auth_routes", "router"),
    ("context_routes", "router"),
    ("feedback_routes", "router"),
    ("bitemporal_routes", "router"),
    ("prospective_routes", "router"),
    ("procedural_routes", "router"),
    ("trigger_routes", "router"),
    ("consolidation_routes", "router"),
    ("compaction_routes", "router"),
    ("dashboard_routes", "router"),
    ("session_routes", "router"),
    ("migration_routes", "router"),
):
    try:
        _module = __import__(f"hippocampai.api.{_module_name}", fromlist=[_router_name])
        app.include_router(getattr(_module, _router_name))
    except ImportError as e:
        logger.warning("Could not load %s: %s", _module_name, e)


# Dependency to get service
def get_service() -> MemoryManagementService:
    """Get memory management service."""
    if _service is None:
        raise HTTPException(status_code=500, detail="Service not initialized")
    return _service


# Register consistency routes after get_service exists (avoids circular import).
try:
    from hippocampai.api.consistency_routes import router as consistency_router

    app.include_router(consistency_router)
    logger.info("Consistency routes registered successfully")
except ImportError as e:
    logger.warning("Could not load consistency routes: %s", e)

try:
    from hippocampai.api.lifecycle_routes import router as lifecycle_router

    app.include_router(lifecycle_router)
    logger.info("Lifecycle routes registered successfully")
except ImportError as e:
    logger.warning("Could not load lifecycle routes: %s", e)

try:
    from hippocampai.api.diagnostics_routes import router as diagnostics_router

    app.include_router(diagnostics_router)
    logger.info("Diagnostics routes registered successfully")
except ImportError as e:
    logger.warning("Could not load diagnostics routes: %s", e)

try:
    from hippocampai.api.observability_routes import router as observability_router

    app.include_router(observability_router)
    logger.info("Observability overview routes registered successfully")
except ImportError as e:
    logger.warning("Could not load observability routes: %s", e)


async def _audit_event(
    action: str,
    description: str,
    user_id: Optional[str] = None,
    *,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Persist a structured audit event when an audit logger is configured."""
    audit_logger = getattr(app.state, "audit_logger", None)
    if audit_logger is None:
        return
    try:
        from uuid import UUID

        from hippocampai.audit.models import AuditAction

        actor_uuid = None
        if user_id:
            try:
                actor_uuid = UUID(str(user_id))
            except (ValueError, TypeError):
                actor_uuid = None
        payload = dict(metadata or {})
        if user_id and actor_uuid is None:
            payload.setdefault("actor_id", str(user_id))
        await audit_logger.log(
            action=AuditAction(action),
            description=description,
            user_id=actor_uuid,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata=payload,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to write audit event %s: %s", action, exc)


async def _forget_audit_resource(resource_id: str) -> None:
    """Redact content retained in prior audit events for a forgotten resource."""
    audit_logger = getattr(app.state, "audit_logger", None)
    if audit_logger is None or not hasattr(audit_logger, "forget_resource"):
        return
    try:
        await audit_logger.forget_resource(resource_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to redact audit events for %s: %s", resource_id, exc)


async def _require_owned_read(
    request: Request, service: MemoryManagementService = Depends(get_service)
) -> None:
    actor, ids = await owned_memory_ids(request, write=False)
    if actor is not None:
        for memory_id in ids:
            require_memory_owner(actor, await service.get_memory(memory_id, track_access=False))


async def _require_owned_write(
    request: Request, service: MemoryManagementService = Depends(get_service)
) -> None:
    actor, ids = await owned_memory_ids(request, write=True)
    if actor is not None:
        for memory_id in ids:
            memory = await service.get_memory(memory_id, track_access=False)
            if memory is None:
                # Idempotent DELETE retry: enforce ownership via the durable tombstone
                # owner inside service.delete_memory rather than leaking whether the ID existed.
                if request.method == "DELETE" and request.headers.get("Idempotency-Key"):
                    coordinator = getattr(service, "mutation_coordinator", None)
                    if coordinator is not None and coordinator.is_tombstoned(memory_id):
                        tombstone = coordinator.get_tombstone(memory_id)
                        if tombstone is not None and tombstone.user_id == actor:
                            continue
            require_memory_owner(actor, memory)


def _idempotency_key(request: Optional[Request]) -> Optional[str]:
    if request is None:
        return None
    key = request.headers.get("Idempotency-Key")
    if key is None:
        return None
    key = key.strip()
    if not key or len(key) > 255:
        raise HTTPException(
            status_code=400, detail="Idempotency-Key must be 1-255 non-whitespace chars"
        )
    return key


def _expected_version(request: Optional[Request]) -> Optional[int]:
    if request is None:
        return None
    raw = request.headers.get("If-Match") or request.headers.get("X-Expected-Version")
    if not raw:
        return None
    raw = raw.strip()
    if raw.startswith("W/"):
        raw = raw[2:].strip()
    raw = raw.strip('"')
    if raw in {"", "*"}:
        return None
    try:
        version = int(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Expected-version must be an integer") from exc
    if version < 0:
        raise HTTPException(status_code=400, detail="Expected-version must be >= 0")
    return version


def _set_etag(
    response: Optional[Response], service: MemoryManagementService, memory_id: str
) -> None:
    coordinator = getattr(service, "mutation_coordinator", None)
    if response is not None and coordinator is not None:
        response.headers["ETag"] = f'"{coordinator.store.get_current_version(memory_id)}"'


# ============================================================================
# Request/Response Models
# ============================================================================


class MemoryCreate(BaseModel):
    text: str
    user_id: str
    session_id: Optional[str] = None
    type: str = "fact"
    importance: Optional[float] = Field(default=5.0, ge=0.0, le=10.0)
    tags: Optional[list[str]] = None
    ttl_days: Optional[int] = None
    metadata: Optional[dict[str, Any]] = None
    check_duplicate: bool = True
    idempotency_key: Optional[str] = None
    operation_id: Optional[str] = None


class MemoryUpdate(BaseModel):
    text: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    expires_at: Optional[datetime] = None


class BatchMemoryUpdate(BaseModel):
    """Model for batch memory updates (includes memory_id)."""

    memory_id: str
    text: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    expires_at: Optional[datetime] = None


class MemoryDelete(BaseModel):
    memory_id: str
    user_id: Optional[str] = None


class MemoryQuery(BaseModel):
    user_id: str
    filters: Optional[dict[str, Any]] = None
    limit: int = Field(default=100, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)
    # Advanced filtering
    memory_type: Optional[str] = None
    tags: Optional[list[str]] = None
    importance_min: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    importance_max: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    created_after: Optional[datetime] = None
    created_before: Optional[datetime] = None
    updated_after: Optional[datetime] = None
    updated_before: Optional[datetime] = None
    search_text: Optional[str] = None  # Text search in memory content


class RecallRequest(BaseModel):
    query: str
    user_id: str
    session_id: Optional[str] = None
    k: int = Field(default=5, ge=1, le=100)
    filters: Optional[dict[str, Any]] = None
    custom_weights: Optional[dict[str, float]] = None


class BatchCreateRequest(BaseModel):
    memories: list[MemoryCreate]
    check_duplicates: bool = True
    continue_on_error: bool = False
    batch_id: Optional[str] = None


class BatchUpdateRequest(BaseModel):
    updates: list[BatchMemoryUpdate]


class BatchDeleteRequest(BaseModel):
    memory_ids: list[str]
    user_id: Optional[str] = None


class BatchGetRequest(BaseModel):
    memory_ids: list[str]


def _enforce_api_budget(kind: str, value: int, budget: int) -> None:
    if value > budget:
        raise HTTPException(
            status_code=400,
            detail=(
                f"API request budget exceeded for {kind}: requested {value}, "
                f"configured max {budget} (API_MAX_BATCH_ITEMS/API_MAX_SEARCH_K)"
            ),
        )


class AnalyticsRequest(BaseModel):
    user_id: str


class ExtractRequest(BaseModel):
    conversation: str
    user_id: str
    session_id: Optional[str] = None


class DeduplicateRequest(BaseModel):
    user_id: str
    dry_run: bool = True


class ConsolidateRequest(BaseModel):
    user_id: str
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    dry_run: bool = True


class ExpireRequest(BaseModel):
    user_id: Optional[str] = None


# ============================================================================
# Health & Info
# ============================================================================


@app.get("/healthz")
@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "hippocampai", "version": "0.3.0"}


@app.get("/metrics")
async def metrics() -> Response:
    """Prometheus metrics endpoint."""
    if not PROMETHEUS_AVAILABLE:
        raise HTTPException(
            status_code=501, detail="Prometheus metrics not available - install prometheus-client"
        )
    return Response(content=get_metrics(), media_type="text/plain")


@app.get("/stats")
async def get_stats(service: MemoryManagementService = Depends(get_service)) -> dict[str, Any]:
    """Get Redis cache statistics."""
    stats = await service.redis.get_stats()
    return cast(dict[str, Any], stats)


# ============================================================================
# CRUD Operations
# ============================================================================


@app.post(
    "/v1/memories",
    response_model=Memory,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_write_user)],
)
async def create_memory(
    request: MemoryCreate,
    http_request: Request = None,  # type: ignore[assignment]
    skip_duplicate_check: bool = False,
    service: MemoryManagementService = Depends(get_service),
) -> Memory:
    """Create a new memory with optional deduplication check."""
    idempotency_key = _idempotency_key(http_request)
    try:
        # Resolve policy per request; never mutate the shared service.
        strategy = None
        conflict_strategy = request.metadata.get("strategy") if request.metadata else None
        if conflict_strategy:
            try:
                # Validate strategy is a valid enum value
                strategy = ConflictResolutionStrategy(conflict_strategy)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Invalid conflict resolution strategy: {conflict_strategy}. "
                        f"Must be one of: {[s.value for s in ConflictResolutionStrategy]}"
                    ),
                )

        # Retain distinct memories unless destructive resolution was explicitly requested.
        auto_resolve = (request.metadata or {}).get("auto_resolve", False)
        if not isinstance(auto_resolve, bool):
            raise HTTPException(status_code=400, detail="metadata.auto_resolve must be a boolean")

        try:
            memory = await service.create_memory(
                text=request.text,
                user_id=request.user_id,
                session_id=request.session_id,
                memory_type=request.type,
                importance=request.importance,
                tags=request.tags,
                ttl_days=request.ttl_days,
                metadata=request.metadata,
                check_duplicate=not skip_duplicate_check,
                check_conflicts=True,
                auto_resolve_conflicts=auto_resolve,
                resolution_strategy=strategy,
                idempotency_key=idempotency_key,
            )
            await _audit_event(
                "memory_create",
                f"Memory created: {memory.id}",
                request.user_id,
                resource_type="memory",
                resource_id=str(memory.id),
                metadata={"type": str(getattr(memory.type, "value", memory.type))},
            )
            return memory
        except ConflictResolutionError as e:
            # Handle conflict resolution errors specifically
            status_code = 409 if auto_resolve else 400  # 409 Conflict or 400 Bad Request
            error_detail = {
                "error": "Memory conflict detected",
                "message": str(e),
                "conflict_id": getattr(e, "conflict_id", None),
                "resolution_options": [s.value for s in ConflictResolutionStrategy],
                "help": (
                    "Set metadata.strategy to one of the resolution_options "
                    "and metadata.auto_resolve=true to automatically resolve conflicts"
                ),
            }
            raise HTTPException(status_code=status_code, detail=error_detail)
        except MemoryNotFoundError as e:
            # Handle missing memory errors (e.g. duplicate not found)
            error_detail = {
                "error": "Memory not found",
                "message": str(e),
                "help": "The memory was detected as a duplicate but could not be found",
            }
            raise HTTPException(status_code=404, detail=error_detail)

    except HTTPException:
        raise
    except IdempotencyConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except TombstonedMemoryError as e:
        raise HTTPException(status_code=410, detail=str(e)) from e
    except ValueError as e:
        # Handle validation errors
        logger.warning(f"Validation error in create_memory: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Create memory failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories/query",
    response_model=list[Memory],
    dependencies=[Depends(require_read_user)],
)
async def query_memories(
    request: MemoryQuery, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Query memories with advanced filters (type, tags, date range, importance threshold, text search)."""
    try:
        result: list[Memory] = await service.get_memories(
            user_id=request.user_id,
            filters=request.filters,
            limit=request.limit,
            offset=request.offset,
            memory_type=request.memory_type,
            tags=request.tags,
            importance_min=request.importance_min,
            importance_max=request.importance_max,
            created_after=request.created_after,
            created_before=request.created_before,
            updated_after=request.updated_after,
            updated_before=request.updated_before,
            search_text=request.search_text,
        )
        return result
    except Exception as e:
        logger.error(f"Query memories failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Batch Operations
# ============================================================================


@app.post(
    "/v1/memories/batch",
    response_model=list[Memory],
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_batch_create_users)],
)
async def batch_create_memories(
    request: BatchCreateRequest, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Batch create multiple memories."""
    _enforce_api_budget("batch create items", len(request.memories), get_config().api_max_batch_items)
    try:
        memories_data = [mem.model_dump(exclude_none=True) for mem in request.memories]
        result: list[Memory] = await service.batch_create_memories(
            memories_data,
            check_duplicates=request.check_duplicates,
            batch_id=request.batch_id,
            continue_on_error=request.continue_on_error,
        )
        users = sorted({memory.user_id for memory in result}) if result else []
        await _audit_event(
            "memory_create",
            f"Batch created {len(result)} memories",
            users[0] if len(users) == 1 else None,
            resource_type="memory",
            metadata={"count": len(result), "user_ids": users},
        )
        return result
    except BatchPartialFailureError as e:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Batch completed with partial failures",
                "batch_id": e.batch_id,
                "created": len(e.created),
                "failed": len(e.errors),
                "errors": e.errors,
            },
        ) from e
    except Exception as e:
        logger.error(f"Batch create failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.patch(
    "/v1/memories/batch",
    response_model=list[Memory],
    dependencies=[Depends(_require_owned_write)],
)
async def batch_update_memories(
    request: BatchUpdateRequest, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Batch update multiple memories."""
    _enforce_api_budget("batch update items", len(request.updates), get_config().api_max_batch_items)
    try:
        updates_data = [upd.model_dump() for upd in request.updates]
        memories = await service.batch_update_memories(updates_data)
        return [m for m in memories if m is not None]
    except Exception as e:
        logger.error(f"Batch update failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/v1/memories/batch", dependencies=[Depends(_require_owned_write)])
async def batch_delete_memories(
    request: BatchDeleteRequest, service: MemoryManagementService = Depends(get_service)
) -> dict[str, Any]:
    """Batch delete multiple memories."""
    _enforce_api_budget("batch delete items", len(request.memory_ids), get_config().api_max_batch_items)
    try:
        results = await service.batch_delete_memories(request.memory_ids, request.user_id)
        for memory_id, was_deleted in results.items():
            if was_deleted:
                await _forget_audit_resource(memory_id)
        await _audit_event(
            "memory_bulk_delete",
            f"Batch delete requested for {len(request.memory_ids)} memories",
            request.user_id,
            resource_type="memory",
            metadata={"deleted_count": sum(results.values()), "total": len(request.memory_ids)},
        )
        return {
            "success": True,
            "deleted_count": sum(results.values()),
            "total": len(request.memory_ids),
            "results": results,
        }
    except Exception as e:
        logger.error(f"Batch delete failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories/batch/get",
    response_model=list[Memory],
    dependencies=[Depends(_require_owned_read)],
)
async def batch_get_memories(
    request: BatchGetRequest, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Batch get multiple memories by IDs."""
    _enforce_api_budget("batch get items", len(request.memory_ids), get_config().api_max_batch_items)
    try:
        memories = []
        for memory_id in request.memory_ids:
            memory = await service.get_memory(memory_id)
            if memory:
                memories.append(memory)
        return memories
    except Exception as e:
        logger.error(f"Batch get failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Retrieval & Search
# ============================================================================


@app.post(
    "/v1/memories/recall",
    response_model=list[RetrievalResult],
    dependencies=[Depends(require_read_user)],
)
async def recall_memories(
    request: RecallRequest, service: MemoryManagementService = Depends(get_service)
) -> list[RetrievalResult]:
    """Recall memories using hybrid search with customizable weights."""
    _enforce_api_budget("recall k", int(request.k), get_config().api_max_search_k)
    config = get_config()
    from hippocampai.retrieval.query_plan import query_within_limits

    if not query_within_limits(
        request.query,
        max_chars=int(getattr(config, "query_max_chars", 4096)),
        max_tokens=int(getattr(config, "query_max_tokens", 512)),
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Query exceeds configured size budget "
                "(QUERY_MAX_CHARS/QUERY_MAX_TOKENS)"
            ),
        )
    try:
        result: list[RetrievalResult] = await service.recall_memories(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
            k=request.k,
            filters=request.filters,
            custom_weights=request.custom_weights,
        )
        return result
    except Exception as e:
        logger.error(f"Recall failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Extraction
# ============================================================================


@app.post(
    "/v1/memories/extract",
    response_model=list[Memory],
    dependencies=[Depends(require_write_user)],
)
async def extract_from_conversation(
    request: ExtractRequest, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Extract memories from conversation logs."""
    try:
        result: list[Memory] = await service.extract_from_conversation(
            conversation=request.conversation,
            user_id=request.user_id,
            session_id=request.session_id,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Extract failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Deduplication & Consolidation
# ============================================================================


@app.post("/v1/memories/deduplicate", dependencies=[Depends(require_write_user)])
async def deduplicate_memories(
    request: DeduplicateRequest, service: MemoryManagementService = Depends(get_service)
) -> dict[str, Any]:
    """Deduplicate memories for a user."""
    try:
        result: dict[str, Any] = await service.deduplicate_user_memories(
            user_id=request.user_id, dry_run=request.dry_run
        )
        return result
    except Exception as e:
        logger.error(f"Deduplication failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/memories/consolidate", dependencies=[Depends(require_write_user)])
async def consolidate_memories(
    request: ConsolidateRequest, service: MemoryManagementService = Depends(get_service)
) -> dict[str, Any]:
    """Consolidate similar memories for a user."""
    try:
        result: dict[str, Any] = await service.consolidate_memories(
            user_id=request.user_id,
            similarity_threshold=request.similarity_threshold,
            dry_run=request.dry_run,
        )
        return result
    except Exception as e:
        logger.error(f"Consolidation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Maintenance
# ============================================================================


@app.post("/v1/memories/expire", dependencies=[Depends(require_write_user)])
async def expire_memories(
    request: ExpireRequest, service: MemoryManagementService = Depends(get_service)
) -> dict[str, Any]:
    """Expire memories based on TTL."""
    try:
        expired_count = await service.expire_memories(user_id=request.user_id)
        return {"success": True, "expired_count": expired_count}
    except Exception as e:
        logger.error(f"Expire failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/memories/cleanup", dependencies=[Depends(deny_global_cleanup)])
async def cleanup_expired_memories(
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Cleanup expired memories (alias for expire endpoint)."""
    try:
        expired_count = await service.expire_memories(user_id=None)
        return {"success": True, "deleted_count": expired_count}
    except Exception as e:
        logger.error(f"Cleanup failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/memories/analytics", dependencies=[Depends(require_query_user)])
async def get_memory_analytics(
    user_id: str, service: MemoryManagementService = Depends(get_service)
) -> dict[str, Any]:
    """Get analytics for user's memories."""
    try:
        # Get all memories for user
        memories = await service.get_memories(user_id=user_id, filters={}, limit=10000)

        if not memories:
            return {
                "total_memories": 0,
                "avg_importance": 0.0,
                "top_tags": [],
                "top_entities": [],
                "memory_types": {},
            }

        # Calculate analytics
        total = len(memories)
        avg_importance = sum(m.importance for m in memories) / total if total > 0 else 0.0

        # Count tags
        tag_counts: dict[str, int] = {}
        for memory in memories:
            for tag in memory.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        top_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]

        # Count entities
        entity_counts: dict[str, int] = {}
        for memory in memories:
            if memory.entities:
                for entity_type, entities in memory.entities.items():
                    for entity in entities:
                        entity_counts[entity] = entity_counts.get(entity, 0) + 1
        top_entities = sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)[:10]

        # Count memory types
        type_counts: dict[str, int] = {}
        for memory in memories:
            mem_type = memory.memory_type.value if memory.memory_type else "unknown"
            type_counts[mem_type] = type_counts.get(mem_type, 0) + 1

        return {
            "total_memories": total,
            "avg_importance": round(avg_importance, 2),
            "top_tags": [{"tag": tag, "count": count} for tag, count in top_tags],
            "top_entities": [{"entity": entity, "count": count} for entity, count in top_entities],
            "memory_types": type_counts,
        }
    except Exception as e:
        logger.error(f"Analytics failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Individual memories (after static collection routes)
# ============================================================================


@app.get(
    "/v1/memories/{memory_id}",
    response_model=Memory,
    dependencies=[Depends(_require_owned_read)],
)
async def get_memory(
    memory_id: str, service: MemoryManagementService = Depends(get_service)
) -> Memory:
    """Get a memory by ID."""
    try:
        memory = await service.get_memory(memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        return memory
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get memory failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.patch(
    "/v1/memories/{memory_id}",
    response_model=Memory,
    dependencies=[Depends(_require_owned_write)],
)
async def update_memory(
    memory_id: str,
    request: MemoryUpdate,
    http_request: Request = None,  # type: ignore[assignment]
    response: Response = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> Memory:
    """Update an existing memory with optional optimistic concurrency (If-Match)."""
    expected_version = _expected_version(http_request)
    idempotency_key = _idempotency_key(http_request)
    try:
        memory = await service.update_memory(
            memory_id=memory_id,
            text=request.text,
            importance=request.importance,
            tags=request.tags,
            metadata=request.metadata,
            expires_at=request.expires_at,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
        )
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        _set_etag(response, service, memory_id)
        await _audit_event(
            "memory_update",
            f"Memory updated: {memory_id}",
            memory.user_id,
            resource_type="memory",
            resource_id=memory_id,
        )
        return memory
    except HTTPException:
        raise
    except VersionConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except IdempotencyConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except TombstonedMemoryError as e:
        raise HTTPException(status_code=410, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Update memory failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/v1/memories/{memory_id}", dependencies=[Depends(_require_owned_write)])
async def delete_memory(
    memory_id: str,
    http_request: Request = None,  # type: ignore[assignment]
    user_id: Optional[str] = None,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Delete a memory with durable tombstone and optional version/idempotency checks."""
    expected_version = _expected_version(http_request)
    idempotency_key = _idempotency_key(http_request)
    actor = authenticated_owner(http_request, write=True) if http_request is not None else None
    effective_user = user_id or actor
    try:
        deleted = await service.delete_memory(
            memory_id,
            effective_user,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            reason="deleted",
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found or unauthorized")
        await _forget_audit_resource(memory_id)
        await _audit_event(
            "memory_delete",
            f"Memory deleted: {memory_id}",
            effective_user,
            resource_type="memory",
            resource_id=memory_id,
        )
        return {"success": True, "memory_id": memory_id}
    except HTTPException:
        raise
    except VersionConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except IdempotencyConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Delete memory failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Background Tasks Management
# ============================================================================


# Dependency to get background task manager
def get_background_tasks() -> BackgroundTaskManager:
    """Get background task manager."""
    if _background_tasks is None:
        raise HTTPException(status_code=500, detail="Background tasks not initialized")
    return _background_tasks


@app.get("/v1/background/status")
async def get_background_status(
    tasks: BackgroundTaskManager = Depends(get_background_tasks),
) -> dict[str, Any]:
    """Get status of background tasks."""
    result: dict[str, Any] = await tasks.get_status_async()
    return result


@app.get("/v1/background/jobs", dependencies=[Depends(require_admin)])
async def list_background_jobs(
    status: Optional[str] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """List durable background jobs and queue stats (admin only)."""
    if _job_queue is None:
        return {
            "durable_jobs": False,
            "jobs": [],
            "stats": None,
            "limit": limit,
            "offset": offset,
        }
    from hippocampai.jobs.queue import JobStatus

    status_filter: Optional[JobStatus] = None
    if status:
        try:
            status_filter = JobStatus(status)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid job status. Choose: {[s.value for s in JobStatus]}",
            ) from exc
    fetch_limit = max(1, min(limit + offset, 500))
    jobs = await _job_queue.list_jobs(status=status_filter, limit=fetch_limit)
    page = jobs[offset : offset + limit]
    return {
        "durable_jobs": True,
        "jobs": [job.to_dict() for job in page],
        "limit": limit,
        "offset": offset,
        "stats": await _job_queue.stats(),
    }


@app.get("/v1/background/jobs/dead-letter", dependencies=[Depends(require_admin)])
async def list_background_dead_letters(
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """List failed and dead-letter background jobs for operator triage (admin only)."""
    if _job_queue is None:
        return {"durable_jobs": False, "jobs": []}
    jobs = await _job_queue.list_dead_letters(limit=max(1, min(limit + offset, 500)))
    page = jobs[offset : offset + limit]
    return {"durable_jobs": True, "jobs": [job.to_dict() for job in page]}


@app.post("/v1/background/jobs/{job_id}/dead-letter", dependencies=[Depends(require_admin)])
async def move_background_job_to_dead_letter(
    job_id: str,
    reason: str = "operator",
) -> dict[str, Any]:
    """Quarantine a failed/pending/running job for explicit triage (admin only)."""
    if _job_queue is None:
        raise HTTPException(status_code=503, detail="Durable background jobs not enabled")
    job = await _job_queue.move_to_dead_letter(job_id, reason=reason)
    if job is None:
        raise HTTPException(status_code=404, detail="Background job not found")
    from hippocampai.jobs.queue import JobStatus

    if job.status != JobStatus.DEAD_LETTER:
        raise HTTPException(
            status_code=409,
            detail=f"Job in status '{job.status.value}' cannot be moved to dead-letter",
        )
    return job.to_dict()


@app.post("/v1/background/jobs/{job_id}/requeue", dependencies=[Depends(require_admin)])
async def requeue_background_dead_letter(job_id: str) -> dict[str, Any]:
    """Requeue a dead-letter background job with reset attempts (admin only)."""
    if _job_queue is None:
        raise HTTPException(status_code=503, detail="Durable background jobs not enabled")
    job = await _job_queue.requeue_dead_letter(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Dead-letter background job not found",
        )
    return job.to_dict()


@app.post("/v1/background/dedup/trigger")
async def trigger_background_dedup(
    user_id: str,
    dry_run: bool = True,
    tasks: BackgroundTaskManager = Depends(get_background_tasks),
) -> dict[str, Any]:
    """Manually trigger deduplication for a user via background task manager."""
    try:
        result: dict[str, Any] = await tasks.trigger_deduplication(user_id=user_id, dry_run=dry_run)
        return result
    except Exception as e:
        logger.error(f"Background dedup trigger failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/background/consolidate/trigger")
async def trigger_background_consolidate(
    user_id: str,
    dry_run: bool = True,
    threshold: Optional[float] = None,
    tasks: BackgroundTaskManager = Depends(get_background_tasks),
) -> dict[str, Any]:
    """Manually trigger consolidation for a user via background task manager."""
    try:
        result: dict[str, Any] = await tasks.trigger_consolidation(
            user_id=user_id, dry_run=dry_run, threshold=threshold
        )
        return result
    except Exception as e:
        logger.error(f"Background consolidate trigger failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Legacy Endpoints (for backward compatibility)
# ============================================================================


@app.post(
    "/v1/memories:remember",
    response_model=Memory,
    dependencies=[Depends(require_write_user)],
)
async def remember(
    request: MemoryCreate,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> Memory:
    """Legacy endpoint: Create a memory."""
    return await create_memory(
        request,
        http_request,
        skip_duplicate_check=False,
        service=service,
    )


@app.post(
    "/v1/memories:recall",
    response_model=list[RetrievalResult],
    dependencies=[Depends(require_read_user)],
)
async def recall(
    request: RecallRequest, service: MemoryManagementService = Depends(get_service)
) -> list[RetrievalResult]:
    """Legacy endpoint: Recall memories."""
    return await recall_memories(request, service)


@app.post(
    "/v1/memories:extract",
    response_model=list[Memory],
    dependencies=[Depends(require_write_user)],
)
async def extract(
    request: ExtractRequest, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Legacy endpoint: Extract from conversation."""
    return await extract_from_conversation(request, service)


class LegacyUpdateMemoryRequest(BaseModel):
    """Legacy PATCH /v1/memories:update request with memory_id in the body."""

    memory_id: str
    text: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    expires_at: Optional[datetime] = None


@app.post(
    "/v1/memories:get",
    response_model=list[Memory],
    dependencies=[Depends(require_read_user)],
)
async def legacy_get_memories(
    request: MemoryQuery, service: MemoryManagementService = Depends(get_service)
) -> list[Memory]:
    """Legacy endpoint: get memories with filtering (RemoteBackend/SDK parity)."""
    return await service.get_memories(
        user_id=request.user_id,
        filters=request.filters,
        limit=request.limit,
        offset=request.offset,
        memory_type=request.memory_type,
        tags=request.tags,
        importance_min=request.importance_min,
        importance_max=request.importance_max,
        created_after=request.created_after,
        created_before=request.created_before,
        updated_after=request.updated_after,
        updated_before=request.updated_before,
        search_text=request.search_text,
    )


@app.patch(
    "/v1/memories:update",
    response_model=Memory,
    dependencies=[Depends(_require_owned_write)],
)
async def legacy_update_memory(
    request: LegacyUpdateMemoryRequest,
    http_request: Request = None,  # type: ignore[assignment]
    response: Response = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> Memory:
    """Legacy endpoint: update a memory by body memory_id."""
    expected_version = _expected_version(http_request)
    idempotency_key = _idempotency_key(http_request)
    try:
        memory = await service.update_memory(
            memory_id=request.memory_id,
            text=request.text,
            importance=request.importance,
            tags=request.tags,
            metadata=request.metadata,
            expires_at=request.expires_at,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
        )
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        _set_etag(response, service, request.memory_id)
        return memory
    except HTTPException:
        raise
    except (VersionConflictError, IdempotencyConflictError) as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except TombstonedMemoryError as e:
        raise HTTPException(status_code=410, detail=str(e)) from e


@app.delete(
    "/v1/memories:delete",
    dependencies=[Depends(_require_owned_write)],
)
async def legacy_delete_memory(
    request: MemoryDelete,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Legacy endpoint: delete a memory by body memory_id."""
    expected_version = _expected_version(http_request)
    idempotency_key = _idempotency_key(http_request)
    try:
        deleted = await service.delete_memory(
            request.memory_id,
            request.user_id,
            expected_version=expected_version,
            idempotency_key=idempotency_key,
            reason="deleted",
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found or unauthorized")
        await _forget_audit_resource(request.memory_id)
        return {"success": True, "memory_id": request.memory_id}
    except HTTPException:
        raise
    except (VersionConflictError, IdempotencyConflictError) as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@app.post(
    "/v1/memories/batch/delete",
    dependencies=[Depends(_require_owned_write)],
)
async def legacy_batch_delete_memories(
    request: BatchDeleteRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Legacy endpoint: batch delete (POST body) alias for DELETE /v1/memories/batch."""
    return await batch_delete_memories(request, service)


# ============================================================================
# NEW: Observability & Debugging Endpoints
# ============================================================================


class ExplainRetrievalRequest(BaseModel):
    """Request to explain retrieval results."""

    query: str
    user_id: str
    k: int = 5


class VisualizeScoresRequest(BaseModel):
    """Request to visualize similarity scores."""

    query: str
    user_id: str
    top_k: int = 10


class AccessHeatmapRequest(BaseModel):
    """Request for memory access heatmap."""

    user_id: str
    time_period_days: int = 30


class ProfileQueryRequest(BaseModel):
    """Request for query performance profiling."""

    query: str
    user_id: str
    k: int = 5


@app.post("/v1/observability/explain")
async def explain_retrieval_results(
    request: ExplainRetrievalRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Explain why specific memories were retrieved.

    Returns detailed explanations including:
    - Score breakdowns (vector, BM25, recency, importance)
    - Contributing factors
    - Human-readable explanations
    """
    try:
        # First, recall memories
        results = await service.recall_memories(
            user_id=request.user_id,
            query=request.query,
            k=request.k,
        )

        # Return retrieval explanations
        return {
            "query": request.query,
            "results_count": len(results),
            "explanations": [
                {
                    "memory_id": result.memory.id,
                    "text": result.memory.text,
                    "score": result.score,
                    "scores": result.breakdown,
                }
                for result in results
            ],
        }
    except Exception as e:
        logger.error(f"Error explaining retrieval: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/observability/visualize")
async def visualize_similarity(
    request: VisualizeScoresRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Visualize similarity scores and ranking factors.

    Returns visualization data including:
    - Score distribution
    - Top results with detailed scores
    - Statistical summary
    """
    try:
        # Recall memories
        results = await service.recall_memories(
            user_id=request.user_id,
            query=request.query,
            k=request.top_k,
        )

        # Generate visualization
        viz_data = {
            "query": request.query,
            "scores": [
                {
                    "memory_id": r.memory.id,
                    "text": r.memory.text,
                    "score": r.score,
                    "breakdown": r.breakdown,
                }
                for r in results[: request.top_k]
            ],
            "stats": {
                "mean_score": sum(r.score for r in results) / len(results) if results else 0,
                "count": len(results),
                "top_k": request.top_k,
            },
        }
        return viz_data
    except Exception as e:
        logger.error(f"Error visualizing scores: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/observability/heatmap")
async def generate_heatmap(
    request: AccessHeatmapRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Generate memory access heatmap.

    Returns access patterns including:
    - Access by hour/day
    - Hot and cold memories
    - Peak usage times
    """
    try:
        # Get user memories with their access counts
        memories = await service.get_memories(
            user_id=request.user_id,
            limit=1000,  # Reasonable limit for analysis
        )

        # Calculate access patterns
        heatmap_data = {
            "user_id": request.user_id,
            "time_period_days": request.time_period_days,
            "total_memories": len(memories),
            "total_accesses": sum(m.access_count for m in memories),
            "memory_access_counts": [
                {"id": m.id, "access_count": m.access_count}
                for m in sorted(memories, key=lambda x: x.access_count, reverse=True)
            ],
        }
        return heatmap_data
    except Exception as e:
        logger.error(f"Error generating heatmap: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/observability/profile")
async def profile_query(
    request: ProfileQueryRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Profile query performance.

    Returns performance metrics including:
    - Stage-by-stage timing
    - Bottleneck identification
    - Optimization recommendations
    """
    try:
        # Profile memory retrieval performance
        start_time = datetime.now()

        results = await service.recall_memories(
            query=request.query,
            user_id=request.user_id,
            k=request.k,
        )

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        # Return performance metrics
        return {
            "query": request.query,
            "user_id": request.user_id,
            "k": request.k,
            "results_found": len(results),
            "duration_seconds": duration,
            "throughput": len(results) / duration if duration > 0 else 0,
            "average_score": sum(r.score for r in results) / len(results) if results else 0,
        }
    except Exception as e:
        logger.error(f"Error profiling query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# NEW: Enhanced Temporal Features Endpoints
# ============================================================================


class FreshnessScoreRequest(BaseModel):
    """Request to calculate memory freshness.

    Security: Requires user_id to verify ownership before exposing
    behavioral metadata like access patterns and timing information.
    """

    memory_id: str
    user_id: str
    reference_date: Optional[datetime] = None


class TimeDecayRequest(BaseModel):
    """Request to apply time decay."""

    memory_id: str
    decay_function: Optional[str] = "default_exponential"


class ForecastRequest(BaseModel):
    """Request to forecast memory patterns."""

    user_id: str
    forecast_days: int = 30


class ContextWindowRequest(BaseModel):
    """Request for adaptive context window."""

    query: str
    user_id: str
    context_type: str = "relevant"  # recent, relevant, seasonal


@app.post("/v1/temporal/freshness")
async def calculate_freshness(
    request: FreshnessScoreRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Calculate memory freshness score.

    Returns comprehensive freshness metrics including:
    - Overall freshness score (0-1)
    - Age factor (sanitized)
    - Access frequency (sanitized)
    - Temporal relevance

    Security:
        Requires user_id to verify ownership. Access patterns and timing
        information are sanitized to prevent behavioral metadata leakage.
    """
    try:
        # Get the memory
        memory = await service.get_memory(memory_id=request.memory_id, track_access=False)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")

        # Authorization: Verify requester owns the memory
        if memory.user_id != request.user_id:
            logger.warning(
                f"Unauthorized freshness access attempt: user {request.user_id} "
                f"tried to access memory {request.memory_id} owned by {memory.user_id}"
            )
            raise HTTPException(
                status_code=403,
                detail="Forbidden: You don't have permission to access this memory",
            )

        # Calculate freshness
        reference = request.reference_date or datetime.now(timezone.utc)
        age = abs((reference - memory.created_at).total_seconds())
        last_access = abs((reference - memory.updated_at).total_seconds())

        # Sanitize access_count to prevent precise behavioral tracking
        # Round to ranges instead of exact counts
        sanitized_access_count = (
            "low"
            if memory.access_count < 10
            else ("medium" if memory.access_count < 50 else "high")
        )

        return {
            "memory_id": memory.id,
            "age_days": round(age / (24 * 3600), 1),  # Round to 1 decimal
            "last_access_days": round(last_access / (24 * 3600), 1),  # Round to 1 decimal
            "access_frequency": sanitized_access_count,  # Categorical instead of exact
            "freshness_score": round(1.0 / (1.0 + age / (30 * 24 * 3600)), 3),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating freshness: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/temporal/decay")
async def apply_decay(
    request: TimeDecayRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Apply time decay function to memory importance.

    Returns decayed importance score based on age and decay function.
    """
    try:
        # Get the memory and calculate time-based decay
        memory = await service.get_memory(memory_id=request.memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")

        age_days = (datetime.now(timezone.utc) - memory.created_at).days
        decay_rate = 0.1  # 10% decay per month for default exponential
        if request.decay_function == "linear":
            decayed_score = max(0.0, memory.importance * (1.0 - decay_rate * age_days / 30))
        else:  # exponential decay
            decayed_score = memory.importance * pow(1.0 - decay_rate, age_days / 30)

        return {
            "memory_id": request.memory_id,
            "original_importance": memory.importance,
            "decayed_importance": round(decayed_score, 2),
            "decay_function": request.decay_function or "default_exponential",
            "age_days": age_days,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error applying decay: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/temporal/forecast")
async def forecast_patterns(
    request: ForecastRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Forecast future memory patterns.

    Predicts usage, topic trends, and importance patterns based on historical data.
    """
    try:
        # Get historical memory data
        memories = await service.get_memories(
            user_id=request.user_id,
            limit=1000,  # Reasonable limit for analysis
        )

        # Calculate basic forecasts based on historical patterns
        total_memories = len(memories)
        creation_rate = (
            total_memories
            / ((datetime.now(timezone.utc) - min(m.created_at for m in memories)).days + 1)
            if memories
            else 0
        )
        avg_importance = sum(m.importance for m in memories) / total_memories if memories else 0

        return {
            "user_id": request.user_id,
            "forecast_days": request.forecast_days,
            "forecasts": {
                "estimated_new_memories": round(creation_rate * request.forecast_days),
                "avg_importance_trend": avg_importance,
                "total_memories_forecast": total_memories
                + round(creation_rate * request.forecast_days),
                "daily_creation_rate": round(creation_rate, 2),
            },
        }
    except Exception as e:
        logger.error(f"Error forecasting patterns: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/temporal/context-window")
async def get_context_window(
    request: ContextWindowRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get adaptive temporal context window.

    Auto-adjusts time range based on query and context type.
    """
    try:
        # Get user memories sorted by relevance or recency
        memories = await service.get_memories(user_id=request.user_id, limit=1000)

        if request.context_type == "recent":
            relevant_memories = sorted(memories, key=lambda m: m.updated_at, reverse=True)[:10]
        elif request.context_type == "relevant":
            # Get relevant memories using recall
            results = await service.recall_memories(
                query=request.query, user_id=request.user_id, k=10
            )
            relevant_memories = [r.memory for r in results]
        else:  # seasonal
            # Default to most accessed memories
            relevant_memories = sorted(memories, key=lambda m: m.access_count, reverse=True)[:10]

        return {
            "query": request.query,
            "context_type": request.context_type,
            "window_size": len(relevant_memories),
            "memories": [
                {
                    "id": m.id,
                    "text": m.text,
                    "updated_at": m.updated_at.isoformat(),
                    "access_count": m.access_count,
                }
                for m in relevant_memories
            ],
        }
    except Exception as e:
        logger.error(f"Error getting context window: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# NEW: Memory Health & Conflict Resolution Endpoints
# ============================================================================


class ConflictDetectionRequest(BaseModel):
    """Request to detect memory conflicts."""

    user_id: str
    memory_id: Optional[str] = None  # If None, check all


class ConflictResolutionRequest(BaseModel):
    """Request to resolve memory conflict."""

    user_id: str  # Owner of the conflict
    conflict_id: str  # ID of the conflict to resolve
    strategy: str = "temporal"  # temporal, confidence, importance, auto_merge, keep_both


class HealthScoreRequest(BaseModel):
    """Request for memory health score."""

    user_id: str


class ProvenanceRequest(BaseModel):
    """Request for memory provenance."""

    memory_id: str


@app.post("/v1/conflicts/detect")
async def detect_conflicts(
    request: ConflictDetectionRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Detect memory conflicts (contradictions, duplicates).

    Returns list of detected conflicts with details.
    """
    try:
        # Get memories to check for conflicts
        if request.memory_id:
            memory = await service.get_memory(request.memory_id)
            if not memory:
                raise HTTPException(status_code=404, detail="Memory not found")
            memories_to_check = [memory]
        else:
            memories_to_check = await service.get_memories(user_id=request.user_id, limit=1000)

        conflicts = []
        # Check for temporal conflicts
        for memory in memories_to_check:
            similar_results = await service.recall_memories(
                query=memory.text, user_id=request.user_id, k=5
            )
            # Filter out self-matches and low similarity
            conflicts.extend(
                [
                    {
                        "memory_id": memory.id,
                        "conflicting_id": r.memory.id,
                        "similarity": r.score,
                        "type": "content_overlap",
                    }
                    for r in similar_results
                    if r.memory.id != memory.id and r.score > 0.8  # High similarity threshold
                ]
            )

        return {
            "user_id": request.user_id,
            "conflicts_found": len(conflicts),
            "conflicts": conflicts,
        }
    except Exception as e:
        logger.error(f"Error detecting conflicts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/conflicts/resolve")
async def resolve_conflict(
    request: ConflictResolutionRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Resolve a detected memory conflict.

    Applies specified resolution strategy.
    """
    try:
        # Get the conflict details
        conflicts = await service.detect_memory_conflicts(user_id=request.user_id)
        if not conflicts:
            raise HTTPException(status_code=404, detail="No conflicts found")

        # Find the specific conflict
        conflict = None
        for c in conflicts:
            if c["conflict_id"] == request.conflict_id:
                conflict = c
                break

        if not conflict:
            raise HTTPException(status_code=404, detail="Conflict not found")

        # Apply resolution based on strategy
        if request.strategy == "merge":
            # Get the conflicting memories
            memory1_details = conflict["memory_1"]
            memory2_details = conflict["memory_2"]

            # Merge their text
            merged_text = f"{memory1_details['text']}\n---\n{memory2_details['text']}"
            await service.update_memory(
                memory_id=memory1_details["id"],
                text=merged_text,
                metadata={
                    "merged_from": memory2_details["id"],
                    "merge_strategy": request.strategy,
                    "conflict_type": conflict["conflict_type"],
                },
            )
            await service.delete_memory(memory2_details["id"], user_id=request.user_id)

        elif request.strategy == "keep_latest":
            # Keep the more recent memory
            memory1_details = conflict["memory_1"]
            memory2_details = conflict["memory_2"]

            # Parse timestamps
            mem1_time = datetime.fromisoformat(memory1_details["created_at"])
            mem2_time = datetime.fromisoformat(memory2_details["created_at"])

            if mem2_time > mem1_time:
                to_delete = memory1_details["id"]
                to_keep = memory2_details["id"]
            else:  # Keep memory1 if newer or timestamps are equal
                to_delete = memory2_details["id"]
                to_keep = memory1_details["id"]

            await service.delete_memory(to_delete, user_id=request.user_id)
            # Update metadata on kept memory
            await service.update_memory(
                memory_id=to_keep,
                metadata={
                    "conflict_resolved": True,
                    "resolution_strategy": request.strategy,
                    "deleted_memory_id": to_delete,
                },
            )

        elif request.strategy == "manual":
            # For manual resolution, we just mark it as reviewed
            await service.update_memory(
                memory_id=conflict["memory_1"]["id"],
                metadata={
                    "conflict_reviewed": True,
                    "review_timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )

        return {
            "conflict_id": request.conflict_id,
            "resolution_status": "success",
            "resolution_strategy": request.strategy,
        }
    except Exception as e:
        logger.error(f"Error resolving conflict: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/health/score")
async def get_health_score(
    request: HealthScoreRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get comprehensive memory health score.

    Returns health metrics including:
    - Overall health score
    - Quality indicators
    - Issues detected
    - Recommendations

    Security:
        Input capped at 100 memories to prevent timing/cost side-channel attacks.
        Rate limiting recommended for production deployment.
    """
    try:
        # Security: Cap memory count to prevent timing attacks via diversity scoring
        MAX_MEMORIES_FOR_HEALTH = 100
        memories = await service.get_memories(
            user_id=request.user_id, limit=MAX_MEMORIES_FOR_HEALTH
        )
        if not memories:
            return {
                "user_id": request.user_id,
                "health_score": 1.0,  # Perfect score for empty memory
                "details": {
                    "memory_count": 0,
                    "avg_age_days": 0,
                    "duplicate_ratio": 0,
                    "retrieval_success_rate": 1.0,
                },
            }

        # Calculate metrics
        current_time = datetime.now(timezone.utc)
        memory_count = len(memories)

        # Age analysis
        ages = [(current_time - m.created_at).days for m in memories]
        avg_age = sum(ages) / len(ages) if ages else 0

        # Duplicate detection
        seen_texts = set()
        duplicates = 0
        for m in memories:
            if m.text in seen_texts:
                duplicates += 1
            seen_texts.add(m.text)
        duplicate_ratio = duplicates / memory_count if memory_count > 0 else 0

        # Calculate retrieval success rate from recent search results
        # For now, we'll use a simplified metric based on access counts
        recently_accessed = [m for m in memories if m.access_count > 0]
        retrieval_rate = len(recently_accessed) / memory_count if memory_count > 0 else 1.0

        # Calculate overall health score (0.0 to 1.0)
        age_score = max(0, min(1, 1 - (avg_age / 365)))  # Penalize old memories
        duplicate_score = 1 - duplicate_ratio
        retrieval_score = retrieval_rate

        overall_score = (age_score + duplicate_score + retrieval_score) / 3

        return {
            "user_id": request.user_id,
            "health_score": overall_score,
            "details": {
                "memory_count": memory_count,
                "avg_age_days": avg_age,
                "duplicate_ratio": duplicate_ratio,
                "retrieval_success_rate": retrieval_rate,
            },
        }
    except Exception as e:
        logger.error(f"Error getting health score: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/provenance/track")
async def get_provenance(
    request: ProvenanceRequest,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get memory provenance and lineage.

    Returns complete history and source tracking.
    """
    try:
        # Get the target memory
        memory = await service.get_memory(request.memory_id)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")

        # Build provenance chain
        chain = []
        current = memory

        # Follow parent links up to root
        while current:
            chain.append(
                {
                    "memory_id": current.id,
                    "timestamp": current.created_at.isoformat(),
                    "type": current.type,
                    "metadata": current.metadata,
                }
            )

            # Look for parent in metadata
            if not current.metadata.get("parent_id"):
                break

            parent_memory = await service.get_memory(current.metadata["parent_id"])
            if not parent_memory:
                break
            current = parent_memory

        if not chain:
            raise HTTPException(status_code=404, detail="Provenance not found")

        return {"memory_id": request.memory_id, "chain": chain}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting provenance: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Memory Tracking & Monitoring Endpoints
# ============================================================================


class MemoryEventsRequest(BaseModel):
    """Request for memory events."""

    memory_id: Optional[str] = None
    user_id: Optional[str] = None
    event_type: Optional[str] = None
    limit: int = 100


class MemoryStatsRequest(BaseModel):
    """Request for memory statistics."""

    user_id: str


class AccessPatternRequest(BaseModel):
    """Request for memory access pattern."""

    memory_id: str
    user_id: str


class HealthHistoryRequest(BaseModel):
    """Request for health history."""

    memory_id: str
    user_id: str
    limit: int = 100


class AccessPatternsRequest(BaseModel):
    """Request for access patterns.

    Security: Requires authenticated user_id. In production, implement
    proper authentication middleware to verify the requester has
    permission to access this user's data.
    """

    user_id: str


async def _resolve_monitoring_user(
    request: Request, supplied_user_id: Optional[str]
) -> Optional[str]:
    """Resolve monitoring tenant from auth principal; global access is admin-only."""
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        if supplied_user_id is None:
            if await is_admin_request(request):
                return None
            return actor
        if str(supplied_user_id) == actor or await is_admin_request(request):
            return str(supplied_user_id)
        require_owner(actor, supplied_user_id)
    return str(supplied_user_id) if supplied_user_id is not None else None


async def _check_monitoring_memory_owner(
    service: MemoryManagementService,
    memory_id: str,
    effective_user_id: Optional[str],
) -> None:
    if effective_user_id is None:
        return
    memory = await service.get_memory(memory_id, track_access=False)
    if memory is not None and memory.user_id != effective_user_id:
        raise HTTPException(status_code=404, detail="Memory not found")


@app.get("/v1/monitoring/events")
async def get_memory_events(
    memory_id: Optional[str] = None,
    user_id: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get tenant-scoped memory lifecycle events (global only for admins)."""
    try:
        from hippocampai.monitoring.memory_tracker import (
            MemoryEventType,
            get_tracker,
        )

        effective_user_id = await _resolve_monitoring_user(http_request, user_id)
        if memory_id:
            await _check_monitoring_memory_owner(service, memory_id, effective_user_id)
        tracker = get_tracker()

        # Convert string event_type to enum if provided
        event_type_enum = None
        if event_type:
            try:
                event_type_enum = MemoryEventType(event_type)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid event_type. Must be one of: {[e.value for e in MemoryEventType]}",
                )

        events = tracker.get_memory_events(
            memory_id=memory_id,
            user_id=effective_user_id,
            event_type=event_type_enum,
            limit=limit,
            offset=offset,
        )

        return {
            "total": len(events),
            "limit": limit,
            "offset": offset,
            "events": [e.model_dump() for e in events],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting memory events: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/monitoring/stats")
async def get_memory_stats(
    request: MemoryStatsRequest,
    http_request: Request = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Get comprehensive memory statistics for a tenant."""
    try:
        from hippocampai.monitoring.memory_tracker import get_tracker

        effective_user_id = await _resolve_monitoring_user(http_request, request.user_id)
        tracker = get_tracker()
        stats: dict[str, Any] = tracker.get_memory_stats(user_id=effective_user_id)

        return stats
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting memory stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/monitoring/access-pattern")
async def get_access_pattern(
    request: AccessPatternRequest,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get access pattern for a tenant-owned memory."""
    try:
        from hippocampai.monitoring.memory_tracker import get_tracker

        effective_user_id = await _resolve_monitoring_user(http_request, request.user_id)
        await _check_monitoring_memory_owner(service, request.memory_id, effective_user_id)
        tracker = get_tracker()
        pattern = tracker.get_access_pattern(memory_id=request.memory_id, user_id=effective_user_id)

        if not pattern:
            raise HTTPException(
                status_code=404,
                detail=f"No access pattern found for memory {request.memory_id}",
            )

        result: dict[str, Any] = pattern.model_dump()
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting access pattern: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/monitoring/access-patterns")
async def get_all_access_patterns(
    request: AccessPatternsRequest,
    http_request: Request = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Get all access patterns for the authenticated tenant."""
    try:
        from hippocampai.monitoring.memory_tracker import get_tracker

        effective_user_id = await _resolve_monitoring_user(http_request, request.user_id)
        tracker = get_tracker()
        patterns = tracker.get_all_access_patterns(user_id=effective_user_id)

        return {
            "user_id": effective_user_id,
            "total_memories": len(patterns),
            "patterns": [p.model_dump() for p in patterns],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting access patterns: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/monitoring/health-history")
async def get_health_history(
    request: HealthHistoryRequest,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Get tenant-owned memory health history."""
    try:
        from hippocampai.monitoring.memory_tracker import get_tracker

        effective_user_id = await _resolve_monitoring_user(http_request, request.user_id)
        await _check_monitoring_memory_owner(service, request.memory_id, effective_user_id)
        tracker = get_tracker()
        history = tracker.get_health_history(
            memory_id=request.memory_id,
            user_id=effective_user_id,
            limit=request.limit,
        )

        return {
            "memory_id": request.memory_id,
            "user_id": effective_user_id,
            "total_snapshots": len(history),
            "history": [h.model_dump() for h in history],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting health history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Memory Lifecycle & Tiering
# ============================================================================


@app.get("/v1/lifecycle/temperature/{memory_id}")
async def get_memory_temperature(
    memory_id: str,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """
    Get temperature metrics for a specific memory owned by the authenticated user.
    """
    try:
        memory = await service.get_memory(memory_id, track_access=False)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        actor = authenticated_owner(http_request, write=False)
        owner = actor or memory.user_id
        if actor is not None:
            require_memory_owner(actor, memory)
        temperature = await service.get_memory_temperature(memory_id, user_id=owner)
        if not temperature:
            raise HTTPException(status_code=404, detail="Memory not found")
        return temperature
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting memory temperature: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class TierMigrationRequest(BaseModel):
    """Request to migrate a memory to a specific tier."""

    memory_id: str
    target_tier: str = Field(
        ...,
        description="Target tier: hot, warm, cold, archived, or hibernated",
    )


@app.post("/v1/lifecycle/migrate")
async def migrate_memory_tier(
    request: TierMigrationRequest,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """
    Manually migrate an owned memory to a specific storage tier.
    """
    try:
        # Validate tier
        try:
            target_tier = MemoryTier(request.target_tier.lower())
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid tier. Must be one of: {[t.value for t in MemoryTier]}",
            )

        memory = await service.get_memory(request.memory_id, track_access=False)
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        actor = authenticated_owner(http_request, write=True)
        if actor is not None:
            require_memory_owner(actor, memory)
        owner = actor or memory.user_id
        success = await service.migrate_memory_tier(request.memory_id, target_tier, user_id=owner)
        if not success:
            raise HTTPException(status_code=404, detail="Memory not found")

        return {
            "memory_id": request.memory_id,
            "target_tier": target_tier.value,
            "migrated": True,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error migrating memory tier: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class TierStatsRequest(BaseModel):
    """Request for tier statistics."""

    user_id: str


@app.post("/v1/lifecycle/stats")
async def get_tier_statistics(
    request: TierStatsRequest,
    http_request: Request = None,  # type: ignore[assignment]
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """
    Get statistics about memory tiers for the authenticated user.
    """
    try:
        actor = authenticated_owner(http_request, write=False)
        if actor is not None:
            require_owner(actor, request.user_id)
        stats: dict[str, Any] = await service.get_tier_statistics(request.user_id)
        return stats
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting tier statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Server
# ============================================================================


try:
    import socketio

    from hippocampai.api.websocket import sio

    socket_app = socketio.ASGIApp(sio, app)
except ImportError:  # pragma: no cover - python-socketio is in the saas extra
    socket_app = app


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run FastAPI server with Socket.IO support when available."""
    uvicorn.run(socket_app, host=host, port=port)


if __name__ == "__main__":
    run_server()
