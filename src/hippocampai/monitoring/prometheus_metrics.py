"""Prometheus metrics integration for HippocampAI."""

import hashlib
import logging
import math
import time
from collections.abc import Mapping
from typing import Any, Callable, Optional, cast

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)

PROMETHEUS_AVAILABLE = False
try:
    from prometheus_client import Counter, Gauge, Histogram, Info, generate_latest

    PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when prometheus-client is absent
    logger.debug("prometheus_client not installed; Prometheus metrics are disabled")

    class _NoopMetric:
        """Minimal no-op stand-in so metric helpers stay import-safe."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def labels(self, *args: Any, **kwargs: Any) -> "_NoopMetric":
            return self

        def inc(self, amount: float = 1) -> None:
            pass

        def observe(self, amount: float) -> None:
            pass

        def set(self, value: float) -> None:
            pass

        def info(self, value: Mapping[str, Any]) -> None:
            pass

        def remove(self, *args: Any, **kwargs: Any) -> None:
            pass

    def Counter(*args: Any, **kwargs: Any) -> _NoopMetric:  # type: ignore[no-redef]
        return _NoopMetric()

    def Gauge(*args: Any, **kwargs: Any) -> _NoopMetric:  # type: ignore[no-redef]
        return _NoopMetric()

    def Histogram(*args: Any, **kwargs: Any) -> _NoopMetric:  # type: ignore[no-redef]
        return _NoopMetric()

    def Info(*args: Any, **kwargs: Any) -> _NoopMetric:  # type: ignore[no-redef]
        return _NoopMetric()

    def generate_latest(*args: Any, **kwargs: Any) -> bytes:  # type: ignore[misc, no-redef]
        return b""

# ==============================================================================
# Application Metrics
# ==============================================================================

# API Request Metrics
http_requests_total = Counter(
    "hippocampai_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

http_request_duration_seconds = Histogram(
    "hippocampai_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0),
)

http_requests_in_progress = Gauge(
    "hippocampai_http_requests_in_progress",
    "HTTP requests currently in progress",
    ["method", "endpoint"],
)

# ==============================================================================
# Memory Operation Metrics
# ==============================================================================

# Memory CRUD Operations
memory_operations_total = Counter(
    "hippocampai_memory_operations_total",
    "Total memory operations",
    ["operation", "status"],
)

memory_operation_duration_seconds = Histogram(
    "hippocampai_memory_operation_duration_seconds",
    "Memory operation duration in seconds",
    ["operation"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# Memory Store Metrics
total_memories = Gauge(
    "hippocampai_total_memories",
    "Total number of memories in the system",
    ["user_id", "memory_type"],
)

memory_size_bytes = Histogram(
    "hippocampai_memory_size_bytes",
    "Memory text size in bytes",
    ["memory_type"],
    buckets=(100, 500, 1000, 2000, 5000, 10000, 50000, 100000),
)

memories_created_total = Counter(
    "hippocampai_memories_created_total",
    "Total memories created",
    ["memory_type"],
)

memories_deleted_total = Counter(
    "hippocampai_memories_deleted_total",
    "Total memories deleted",
    ["memory_type"],
)

# ==============================================================================
# Search & Retrieval Metrics
# ==============================================================================

search_requests_total = Counter(
    "hippocampai_search_requests_total",
    "Total search requests",
    ["search_type", "status"],
)

search_duration_seconds = Histogram(
    "hippocampai_search_duration_seconds",
    "Search operation duration in seconds",
    ["search_type"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

search_results_count = Histogram(
    "hippocampai_search_results_count",
    "Number of results returned from search",
    buckets=(0, 1, 5, 10, 20, 50, 100, 500),
)

retrieval_stage_duration_seconds = Histogram(
    "hippocampai_retrieval_stage_duration_seconds",
    "Retrieval pipeline stage duration in seconds",
    ["stage"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

retrieval_rerank_skipped_total = Counter(
    "hippocampai_retrieval_rerank_skipped_total",
    "Total retrieval rerank skips",
    ["reason"],
)

retrieval_candidates_count = Histogram(
    "hippocampai_retrieval_candidates_count",
    "Retrieval candidate count per pipeline stage",
    ["stage"],
    buckets=(0, 1, 5, 10, 20, 50, 100, 250, 500, 1000, 2000),
)

database_round_trips_total = Counter(
    "hippocampai_database_round_trips_total",
    "Total database round trips",
    ["backend", "operation", "status"],
)

# Cache Metrics
cache_hits_total = Counter(
    "hippocampai_cache_hits_total",
    "Total cache hits",
    ["cache_type"],
)

cache_misses_total = Counter(
    "hippocampai_cache_misses_total",
    "Total cache misses",
    ["cache_type"],
)

cache_hit_rate = Gauge(
    "hippocampai_cache_hit_rate",
    "Cache hit rate (0-1)",
    ["cache_type"],
)

# ==============================================================================
# Advanced Feature Metrics
# ==============================================================================

# Conflict Resolution
conflicts_detected_total = Counter(
    "hippocampai_conflicts_detected_total",
    "Total memory conflicts detected",
    ["conflict_type"],
)

conflicts_resolved_total = Counter(
    "hippocampai_conflicts_resolved_total",
    "Total conflicts resolved",
    ["resolution_strategy"],
)

# Memory Health
memory_health_score = Gauge(
    "hippocampai_memory_health_score",
    "Memory health score (0-100)",
    ["user_id"],
)

stale_memories_count = Gauge(
    "hippocampai_stale_memories_count",
    "Number of stale memories detected",
    ["user_id"],
)

duplicate_memories_count = Gauge(
    "hippocampai_duplicate_memories_count",
    "Number of duplicate memories detected",
    ["user_id"],
)

# Temporal Features
memory_freshness_score = Gauge(
    "hippocampai_memory_freshness_score",
    "Memory freshness score (0-1)",
    ["memory_id"],
)

memory_age_days = Histogram(
    "hippocampai_memory_age_days",
    "Memory age in days",
    buckets=(1, 7, 14, 30, 60, 90, 180, 365),
)

# ==============================================================================
# Background Task Metrics
# ==============================================================================

background_tasks_total = Counter(
    "hippocampai_background_tasks_total",
    "Total background tasks executed",
    ["task_name", "status"],
)

background_task_duration_seconds = Histogram(
    "hippocampai_background_task_duration_seconds",
    "Background task duration in seconds",
    ["task_name"],
    buckets=(1, 5, 10, 30, 60, 300, 600, 1800, 3600),
)

deduplication_runs_total = Counter(
    "hippocampai_deduplication_runs_total",
    "Total deduplication runs",
    ["status"],
)

consolidation_runs_total = Counter(
    "hippocampai_consolidation_runs_total",
    "Total consolidation runs",
    ["status"],
)

# ==============================================================================
# Span Index, Ingestion & Lifecycle Observability Metrics
# ==============================================================================

span_index_ready = Gauge(
    "hippocampai_span_index_ready",
    "Child-span vector index readiness (1=ready, 0=not ready)",
    ["scope"],
)

span_index_checkpoint_lag = Gauge(
    "hippocampai_span_index_checkpoint_lag",
    "Child-span index write-version checkpoint lag",
    ["scope"],
)

span_index_outbox_pending = Gauge(
    "hippocampai_span_index_outbox_pending",
    "Pending child-span index outbox operations",
    ["scope"],
)

span_index_outbox_failed = Gauge(
    "hippocampai_span_index_outbox_failed",
    "Failed/dead-letter child-span index outbox operations",
    ["scope"],
)

span_index_rebuild_progress = Gauge(
    "hippocampai_span_index_rebuild_progress",
    "Child-span index rebuild progress (0-1 fraction)",
    ["scope"],
)

span_index_sync_duration_seconds = Histogram(
    "hippocampai_span_index_sync_duration_seconds",
    "Child-span index sync duration in seconds",
    ["scope", "result"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

ingestion_searchable_delay_seconds = Histogram(
    "hippocampai_ingestion_searchable_delay_seconds",
    "Delay from memory ingestion until searchable in seconds",
    ["memory_type", "status"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 300.0),
)

memory_lifecycle_activity_total = Counter(
    "hippocampai_memory_lifecycle_activity_total",
    "Total memory lifecycle activities",
    ["activity", "tier"],
)

deletion_verification_failures_total = Counter(
    "hippocampai_deletion_verification_failures_total",
    "Total deletion verification failures",
    ["stage", "reason"],
)

# ==============================================================================
# Vector Database Metrics
# ==============================================================================

qdrant_operations_total = Counter(
    "hippocampai_qdrant_operations_total",
    "Total Qdrant operations",
    ["operation", "collection", "status"],
)

qdrant_operation_duration_seconds = Histogram(
    "hippocampai_qdrant_operation_duration_seconds",
    "Qdrant operation duration in seconds",
    ["operation", "collection"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

vector_search_latency_seconds = Histogram(
    "hippocampai_vector_search_latency_seconds",
    "Vector search latency in seconds",
    ["collection"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

# ==============================================================================
# System Metrics
# ==============================================================================

# Application Info
app_info = Info("hippocampai_app", "HippocampAI application information")
app_info.info(
    {
        "version": "0.3.0",
        "environment": "production",
    }
)

# Active connections
active_connections = Gauge(
    "hippocampai_active_connections",
    "Number of active connections",
)

# Error Metrics
errors_total = Counter(
    "hippocampai_errors_total",
    "Total errors encountered",
    ["error_type", "operation"],
)

# ==============================================================================
# Middleware
# ==============================================================================


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Middleware to collect HTTP request metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and collect metrics."""
        # Skip metrics endpoint itself
        if request.url.path == "/metrics":
            return cast(Response, await call_next(request))

        method = request.method
        endpoint = request.url.path

        # Track in-progress requests
        http_requests_in_progress.labels(method=method, endpoint=endpoint).inc()

        # Time the request
        start_time = time.time()

        try:
            response = await call_next(request)
            status = response.status_code

            # Record metrics
            duration = time.time() - start_time
            http_requests_total.labels(
                method=method,
                endpoint=endpoint,
                status=status,
            ).inc()
            http_request_duration_seconds.labels(
                method=method,
                endpoint=endpoint,
            ).observe(duration)

            return cast(Response, response)

        except Exception as e:
            # Record error
            errors_total.labels(
                error_type=type(e).__name__,
                operation="http_request",
            ).inc()
            raise

        finally:
            # Always decrement in-progress counter
            http_requests_in_progress.labels(method=method, endpoint=endpoint).dec()


# ==============================================================================
# Helper Functions
# ==============================================================================

_SCOPE_LABELS = frozenset({"all", "facts", "prefs", "default", "unknown", "other"})
_SPAN_SYNC_RESULTS = frozenset(
    {
        "success",
        "failure",
        "error",
        "incomplete",
        "skipped",
        "changed",
        "unchanged",
        "rebuilt",
        "other",
    }
)
_SPAN_SYNC_RESULT_ALIASES = {
    "failed": "failure",
    "ok": "success",
    "noop": "unchanged",
    "rebuild": "rebuilt",
}
_RERANK_SKIP_REASONS = frozenset(
    {
        "disabled",
        "fast_profile",
        "exact_match",
        "calibrated_confidence",
        "deadline_timeout",
        "other",
    }
)
_RERANK_SKIP_ALIASES = {
    "timeout": "deadline_timeout",
    "fast": "fast_profile",
    "confidence": "calibrated_confidence",
    "exact": "exact_match",
}
_RETRIEVAL_STAGES = frozenset(
    {"vector", "bm25", "lexical", "span", "graph", "fused", "hybrid", "rerank", "final", "other"}
)
_RETRIEVAL_STAGE_ALIASES = {
    "vector_search": "vector",
    "bm25_search": "bm25",
    "lexical_search": "lexical",
    "lexical_sync": "lexical",
    "span_index": "span",
    "span_index_sync": "span",
    "fusion": "fused",
    "scoring": "final",
}
_DB_BACKENDS = frozenset(
    {"qdrant", "redis", "sqlite", "postgres", "lexical", "mutation", "metadata", "other"}
)
_DB_BACKEND_ALIASES = {"postgresql": "postgres", "sql": "sqlite"}
_DB_OPERATIONS = frozenset(
    {
        "get",
        "get_many",
        "search",
        "query",
        "upsert",
        "update",
        "delete",
        "scroll",
        "set",
        "setex",
        "zadd",
        "keys",
        "ttl",
        "execute",
        "fetch",
        "fetchrow",
        "commit",
        "begin",
        "close",
        "connect",
        "other",
    }
)
_DB_STATUSES = frozenset({"success", "error", "failure", "timeout", "skipped", "retry", "other"})
_DB_STATUS_ALIASES = {"ok": "success", "failed": "error"}
_CACHE_TYPES = frozenset({"query", "embedding", "retrieval", "memory", "search", "other"})
_CACHE_TYPE_ALIASES = {"cache": "query"}
_INGESTION_MEMORY_TYPES = frozenset(
    {
        "preference",
        "fact",
        "goal",
        "habit",
        "event",
        "context",
        "summary",
        "procedural",
        "prospective",
        "unknown",
        "other",
    }
)
_INGESTION_STATUSES = frozenset(
    {"success", "error", "failure", "timeout", "skipped", "queue_full", "other"}
)
_INGESTION_STATUS_ALIASES = {"ok": "success", "failed": "error"}
_LIFECYCLE_ACTIVITIES = frozenset(
    {
        "created",
        "updated",
        "deleted",
        "retrieved",
        "searched",
        "consolidated",
        "deduplicated",
        "conflict_detected",
        "conflict_resolved",
        "accessed",
        "archived",
        "expired",
        "migrated",
        "promoted",
        "demoted",
        "purged",
        "forgotten",
        "restored",
        "health_check",
        "other",
    }
)
_LIFECYCLE_ACTIVITY_ALIASES = {
    "create": "created",
    "update": "updated",
    "delete": "deleted",
    "retrieve": "retrieved",
    "search": "searched",
    "consolidate": "consolidated",
    "dedup": "deduplicated",
    "archive": "archived",
    "expire": "expired",
    "migrate": "migrated",
    "promote": "promoted",
    "purge": "purged",
    "forget": "forgotten",
}
_LIFECYCLE_TIERS = frozenset(
    {"hot", "warm", "cold", "archived", "hibernated", "unknown", "none", "other"}
)
_DELETION_STAGES = frozenset(
    {
        "visibility_revoked",
        "vector_deleted",
        "lexical_index_deleted",
        "lifecycle_artifacts_cleaned",
        "mutation_snapshots_scrubbed",
        "cache_invalidated",
        "backup_implications_recorded",
        "verified",
        "span_deletion",
        "tombstone",
        "other",
    }
)
_DELETION_STAGE_ALIASES = {
    "vector": "vector_deleted",
    "lexical": "lexical_index_deleted",
    "lifecycle": "lifecycle_artifacts_cleaned",
    "mutations": "mutation_snapshots_scrubbed",
    "cache": "cache_invalidated",
    "backups": "backup_implications_recorded",
    "verify": "verified",
    "span": "span_deletion",
}
_DELETION_REASONS = frozenset(
    {
        "verification_failed",
        "missing_tombstone",
        "vector_still_visible",
        "span_still_visible",
        "content_reference_remaining",
        "snapshot_purge_failed",
        "timeout",
        "error",
        "other",
    }
)
_DELETION_REASON_ALIASES = {
    "failed": "verification_failed",
    "tombstone_missing": "missing_tombstone",
    "vector_visible": "vector_still_visible",
    "span_visible": "span_still_visible",
    "content_reference": "content_reference_remaining",
    "snapshot_failed": "snapshot_purge_failed",
    "failure": "error",
}


def _finite_number(value: Any, *, nonnegative: bool = True) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if nonnegative and number < 0:
        return None
    return number


def _nonnegative_int(value: Any) -> Optional[int]:
    number = _finite_number(value, nonnegative=True)
    if number is None:
        return None
    return int(number)


def _optional_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "ready", "ok", "success"}:
            return True
        if lowered in {"false", "0", "no", "not_ready", "unready", "failed", "error"}:
            return False
    return None


def _normalized_token(
    value: Any,
    allowed: frozenset[str],
    aliases: Optional[Mapping[str, str]] = None,
    default: str = "other",
) -> str:
    if value is None:
        return default
    raw = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if not raw:
        return default
    if aliases is not None and raw in aliases:
        raw = aliases[raw]
    return raw if raw in allowed else default


def _safe_scope_label(value: Any) -> str:
    """Return a bounded label that never contains raw user IDs or memory text."""
    if value is None:
        return "all"
    raw = str(value).strip().lower()
    if not raw:
        return "all"
    if raw in _SCOPE_LABELS:
        return raw
    if raw.endswith("facts"):
        return "facts"
    if raw.endswith("prefs"):
        return "prefs"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"scope_{digest}"


def _safe_metric_action(action: Callable[[], None]) -> None:
    try:
        action()
    except Exception:  # noqa: BLE001
        logger.debug("Prometheus metric update failed", exc_info=True)


def _set_gauge(metric: Any, labels: dict[str, str], value: float) -> None:
    if metric is None:
        return
    _safe_metric_action(lambda: metric.labels(**labels).set(value))


def _inc_counter(metric: Any, labels: dict[str, str], amount: float = 1.0) -> None:
    if metric is None or amount <= 0:
        return
    _safe_metric_action(lambda: metric.labels(**labels).inc(amount))


def _observe_histogram(metric: Any, labels: dict[str, str], value: float) -> None:
    if metric is None:
        return
    _safe_metric_action(lambda: metric.labels(**labels).observe(value))


def record_memory_operation(
    operation: str,
    duration: float,
    status: str = "success",
    memory_type: str = "unknown",
) -> None:
    """Record a memory operation metric."""
    memory_operations_total.labels(
        operation=operation,
        status=status,
    ).inc()
    memory_operation_duration_seconds.labels(
        operation=operation,
    ).observe(duration)


def record_search_operation(
    search_type: str,
    duration: float,
    result_count: int,
    status: str = "success",
) -> None:
    """Record a search operation metric."""
    search_requests_total.labels(
        search_type=search_type,
        status=status,
    ).inc()
    search_duration_seconds.labels(
        search_type=search_type,
    ).observe(duration)
    search_results_count.observe(result_count)


def record_cache_access(cache_type: str, hit: bool) -> None:
    """Record a cache access metric."""
    if hit:
        cache_hits_total.labels(cache_type=cache_type).inc()
    else:
        cache_misses_total.labels(cache_type=cache_type).inc()


def update_memory_health_metrics(user_id: str, health_data: dict[str, Any]) -> None:
    """Update memory health metrics."""
    memory_health_score.labels(user_id=user_id).set(health_data.get("overall_score", 0))
    stale_memories_count.labels(user_id=user_id).set(len(health_data.get("stale_memories", [])))
    duplicate_memories_count.labels(user_id=user_id).set(len(health_data.get("duplicates", [])))


def _update_span_scope_metrics(
    scope_label: str,
    status: Mapping[str, Any],
) -> tuple[Optional[bool], Optional[int], Optional[int], Optional[int]]:
    ready = _optional_bool(status.get("ready"))
    if ready is not None:
        _set_gauge(span_index_ready, {"scope": scope_label}, 1.0 if ready else 0.0)

    pending = _nonnegative_int(status.get("pending"))
    if pending is not None:
        _set_gauge(span_index_outbox_pending, {"scope": scope_label}, float(pending))

    failed = _nonnegative_int(status.get("failed"))
    if failed is None:
        failed = _nonnegative_int(status.get("dead_letter"))
    if failed is not None:
        _set_gauge(span_index_outbox_failed, {"scope": scope_label}, float(failed))

    lag = _nonnegative_int(status.get("write_version_lag"))
    if lag is not None:
        _set_gauge(span_index_checkpoint_lag, {"scope": scope_label}, float(lag))

    return ready, pending, failed, lag


def observe_span_index_status(status: Any) -> None:
    """Update span-index gauges from retriever.span_index_status()/indexing_status().

    Accepts both aggregate status dicts (``ready`` + ``scopes`` keyed by
    collection) and single-scope ``indexing_status`` dicts. Missing or invalid
    fields are ignored, and all label values are bounded/hashed so raw user IDs
    or memory text never reach Prometheus labels.
    """
    if not isinstance(status, Mapping):
        return

    scopes = status.get("scopes")
    processed = 0
    if isinstance(scopes, Mapping) and scopes:
        ready_values: list[bool] = []
        pending_total: Optional[int] = None
        failed_total: Optional[int] = None
        lag_max: Optional[int] = None
        for scope_key, scope_status in scopes.items():
            if not isinstance(scope_status, Mapping):
                continue
            ready, pending, failed, lag = _update_span_scope_metrics(
                _safe_scope_label(scope_key), scope_status
            )
            processed += 1
            if ready is not None:
                ready_values.append(ready)
            if pending is not None:
                pending_total = pending if pending_total is None else pending_total + pending
            if failed is not None:
                failed_total = failed if failed_total is None else failed_total + failed
            if lag is not None:
                lag_max = lag if lag_max is None else max(lag_max, lag)

        if processed:
            overall_ready = _optional_bool(status.get("ready"))
            if overall_ready is None and ready_values and len(ready_values) == processed:
                overall_ready = all(ready_values)
            if overall_ready is not None:
                _set_gauge(span_index_ready, {"scope": "all"}, 1.0 if overall_ready else 0.0)
            if pending_total is not None:
                _set_gauge(span_index_outbox_pending, {"scope": "all"}, float(pending_total))
            if failed_total is not None:
                _set_gauge(span_index_outbox_failed, {"scope": "all"}, float(failed_total))
            if lag_max is not None:
                _set_gauge(span_index_checkpoint_lag, {"scope": "all"}, float(lag_max))
            return

    scope_value = status.get("collection") or status.get("scope") or "all"
    _update_span_scope_metrics(_safe_scope_label(scope_value), status)


def observe_span_index_outbox_counts(counts: Any, scope: Any = "all") -> None:
    """Update span-index outbox gauges from ``SpanIndexStateStore.outbox_counts``."""
    if not isinstance(counts, Mapping):
        return
    scope_label = _safe_scope_label(scope)
    pending = _nonnegative_int(counts.get("pending"))
    if pending is not None:
        _set_gauge(span_index_outbox_pending, {"scope": scope_label}, float(pending))
    failed = _nonnegative_int(counts.get("failed"))
    if failed is None:
        failed = _nonnegative_int(counts.get("dead_letter"))
    if failed is not None:
        _set_gauge(span_index_outbox_failed, {"scope": scope_label}, float(failed))


def observe_span_index_sync_duration(
    duration_seconds: Any,
    scope: Any = "all",
    result: Any = "success",
) -> None:
    """Observe a child-span index sync/reconcile duration."""
    duration = _finite_number(duration_seconds, nonnegative=True)
    if duration is None:
        return
    scope_label = _safe_scope_label(scope)
    result_label = _normalized_token(result, _SPAN_SYNC_RESULTS, _SPAN_SYNC_RESULT_ALIASES)
    _observe_histogram(
        span_index_sync_duration_seconds,
        {"scope": scope_label, "result": result_label},
        duration,
    )


def set_span_index_rebuild_progress(scope: Any, progress: Any) -> None:
    """Set child-span index rebuild progress (clamped to the 0-1 range)."""
    number = _finite_number(progress, nonnegative=True)
    if number is None:
        return
    _set_gauge(
        span_index_rebuild_progress,
        {"scope": _safe_scope_label(scope)},
        min(1.0, number),
    )


def observe_span_index_rebuild_progress(progress: Any, scope: Any = "all") -> None:
    """Set child-span index rebuild progress with progress first (0-1 range)."""
    set_span_index_rebuild_progress(scope, progress)


def record_retrieval_rerank_skipped(reason: Any = "other", count: Any = 1) -> None:
    """Count retrieval rerank skips by bounded reason label."""
    amount = _nonnegative_int(count)
    if amount is None or amount == 0:
        return
    reason_label = _normalized_token(reason, _RERANK_SKIP_REASONS, _RERANK_SKIP_ALIASES)
    _inc_counter(retrieval_rerank_skipped_total, {"reason": reason_label}, float(amount))


def observe_retrieval_candidates(stage: Any, count: Any) -> None:
    """Observe retrieval candidate counts by bounded pipeline stage."""
    candidates = _nonnegative_int(count)
    if candidates is None:
        return
    stage_label = _normalized_token(stage, _RETRIEVAL_STAGES, _RETRIEVAL_STAGE_ALIASES)
    _observe_histogram(retrieval_candidates_count, {"stage": stage_label}, float(candidates))


def record_database_round_trip(
    backend: Any,
    operation: Any = "other",
    status: Any = "success",
    count: Any = 1,
) -> None:
    """Count database round trips by bounded backend/operation/status labels."""
    amount = _nonnegative_int(count)
    if amount is None or amount == 0:
        return
    backend_label = _normalized_token(backend, _DB_BACKENDS, _DB_BACKEND_ALIASES)
    operation_label = _normalized_token(operation, _DB_OPERATIONS)
    status_label = _normalized_token(status, _DB_STATUSES, _DB_STATUS_ALIASES)
    _inc_counter(
        database_round_trips_total,
        {"backend": backend_label, "operation": operation_label, "status": status_label},
        float(amount),
    )


def observe_retrieval_cache_access(cache_type: Any = "query", hit: Any = True) -> None:
    """Record retrieval cache hits/misses using the existing cache counters."""
    resolved = _optional_bool(hit)
    if resolved is None:
        return
    cache_label = _normalized_token(cache_type, _CACHE_TYPES, _CACHE_TYPE_ALIASES)
    metric = cache_hits_total if resolved else cache_misses_total
    _inc_counter(metric, {"cache_type": cache_label})


def observe_ingestion_searchable_delay(
    delay_seconds: Any,
    memory_type: Any = "other",
    status: Any = "success",
) -> None:
    """Observe delay from ingestion until a memory is searchable."""
    delay = _finite_number(delay_seconds, nonnegative=True)
    if delay is None:
        return
    memory_type_label = _normalized_token(memory_type, _INGESTION_MEMORY_TYPES)
    status_label = _normalized_token(status, _INGESTION_STATUSES, _INGESTION_STATUS_ALIASES)
    _observe_histogram(
        ingestion_searchable_delay_seconds,
        {"memory_type": memory_type_label, "status": status_label},
        delay,
    )


def record_memory_lifecycle_activity(activity: Any, tier: Any = "unknown", count: Any = 1) -> None:
    """Count memory lifecycle activities by bounded activity/tier labels."""
    amount = _nonnegative_int(count)
    if amount is None or amount == 0:
        return
    activity_label = _normalized_token(activity, _LIFECYCLE_ACTIVITIES, _LIFECYCLE_ACTIVITY_ALIASES)
    tier_label = _normalized_token(tier, _LIFECYCLE_TIERS)
    _inc_counter(
        memory_lifecycle_activity_total,
        {"activity": activity_label, "tier": tier_label},
        float(amount),
    )


def record_deletion_verification_failure(
    stage: Any = "verified",
    reason: Any = "other",
    count: Any = 1,
) -> None:
    """Count deletion verification failures by bounded stage/reason labels."""
    amount = _nonnegative_int(count)
    if amount is None or amount == 0:
        return
    stage_label = _normalized_token(stage, _DELETION_STAGES, _DELETION_STAGE_ALIASES)
    reason_label = _normalized_token(reason, _DELETION_REASONS, _DELETION_REASON_ALIASES)
    _inc_counter(
        deletion_verification_failures_total,
        {"stage": stage_label, "reason": reason_label},
        float(amount),
    )


def record_deletion_verification(stage: Any, verified: Any, reason: Any = "other") -> None:
    """Record deletion verification outcome; failures only increment failure counter."""
    outcome = _optional_bool(verified)
    if outcome is False:
        record_deletion_verification_failure(stage, reason)


if PROMETHEUS_AVAILABLE:

    def get_metrics() -> bytes:
        """Get Prometheus metrics in text format."""
        return generate_latest()


__all__ = [
    "PROMETHEUS_AVAILABLE",
    "PrometheusMiddleware",
    "active_connections",
    "app_info",
    "background_task_duration_seconds",
    "background_tasks_total",
    "cache_hit_rate",
    "cache_hits_total",
    "cache_misses_total",
    "conflicts_detected_total",
    "conflicts_resolved_total",
    "consolidation_runs_total",
    "database_round_trips_total",
    "deduplication_runs_total",
    "deletion_verification_failures_total",
    "duplicate_memories_count",
    "errors_total",
    "http_request_duration_seconds",
    "http_requests_in_progress",
    "http_requests_total",
    "ingestion_searchable_delay_seconds",
    "memories_created_total",
    "memories_deleted_total",
    "memory_age_days",
    "memory_freshness_score",
    "memory_health_score",
    "memory_lifecycle_activity_total",
    "memory_operation_duration_seconds",
    "memory_operations_total",
    "memory_size_bytes",
    "observe_ingestion_searchable_delay",
    "observe_retrieval_cache_access",
    "observe_retrieval_candidates",
    "observe_span_index_outbox_counts",
    "observe_span_index_rebuild_progress",
    "observe_span_index_status",
    "observe_span_index_sync_duration",
    "qdrant_operation_duration_seconds",
    "qdrant_operations_total",
    "record_cache_access",
    "record_database_round_trip",
    "record_deletion_verification",
    "record_deletion_verification_failure",
    "record_memory_lifecycle_activity",
    "record_memory_operation",
    "record_retrieval_rerank_skipped",
    "record_search_operation",
    "retrieval_candidates_count",
    "retrieval_rerank_skipped_total",
    "retrieval_stage_duration_seconds",
    "search_duration_seconds",
    "search_requests_total",
    "search_results_count",
    "set_span_index_rebuild_progress",
    "span_index_checkpoint_lag",
    "span_index_outbox_failed",
    "span_index_outbox_pending",
    "span_index_ready",
    "span_index_rebuild_progress",
    "span_index_sync_duration_seconds",
    "stale_memories_count",
    "total_memories",
    "update_memory_health_metrics",
    "vector_search_latency_seconds",
]

if PROMETHEUS_AVAILABLE:
    __all__.append("get_metrics")
