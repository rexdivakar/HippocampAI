"""Phase 69: outage recovery, backpressure, backup integrity, OTel metrics and deployment compatibility."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from hippocampai.config import Config
from hippocampai.consistency import MutationStore
from hippocampai.deployment.metadata import (
    RestoreError,
    backup_metadata,
    migrate_metadata,
    restore_metadata,
)
from hippocampai.deployment.profiles import validate_deployment_profile
from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.storage.local_store import (
    LocalMemoryKVStore,
    create_memory_kv_store,
)
from hippocampai.telemetry_export import (
    export_metrics_otlp,
    normalize_otlp_metrics_endpoint,
    prometheus_text_to_otlp_metrics,
)

pytestmark = pytest.mark.unit


class _OutageQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self) -> None:
        self.search_calls = 0

    def is_collection_empty(self, collection_name):
        return False

    def search(self, collection_name, vector, limit=100, filters=None, **kwargs):
        self.search_calls += 1
        raise ConnectionError("qdrant unavailable")

    def get_many(self, collection_name, ids):
        raise ConnectionError("qdrant unavailable")

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        raise ConnectionError("qdrant unavailable")


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)

    def encode(self, texts):
        return np.array([[0.1, 0.2] for _ in texts], dtype=np.float32)


class _Reranker:
    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


def _payload(doc_id: str, text: str) -> dict:
    return {
        "id": doc_id,
        "user_id": "alice",
        "text": text,
        "type": "fact",
        "session_id": "s1",
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }


def test_retriever_degrades_to_lexical_when_qdrant_search_is_unavailable(tmp_path, caplog):
    retriever = HybridRetriever(
        qdrant_store=_OutageQdrant(),
        embedder=_Embedder(),
        reranker=_Reranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        top_k_qdrant=10,
        top_k_final=10,
    )
    store = retriever._lexical_store
    assert store is not None
    payload = _payload("doc1", "Alice outage fallback telescope note")
    store.upsert_many("alice", "facts", [("doc1", payload["text"], payload)])
    store.mark_synced("alice", applied_version=0, initialized=True)
    results = retriever.retrieve(
        "outage fallback telescope",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert [result.memory.id for result in results] == ["doc1"]
    assert "continuing degraded" in caplog.text

    # If both backends are unavailable, recall degrades to an empty result rather
    # than crashing the request path.
    store.delete("alice", "doc1", "facts")
    empty = retriever.retrieve(
        "outage fallback telescope",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert empty == []
    retriever.close_lexical_store()


@pytest.mark.asyncio
async def test_redis_auto_fallback_to_local_cache_and_strict_redis_error(monkeypatch):
    from hippocampai.storage.redis_store import AsyncMemoryKVStore

    async def failing_connect(self):
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(AsyncMemoryKVStore, "connect", failing_connect)
    fallback = await create_memory_kv_store(
        "redis://127.0.0.1:1/0", cache_ttl=60, backend="auto"
    )
    assert isinstance(fallback, LocalMemoryKVStore)
    assert fallback.backend_name == "local"
    await fallback.set_memory("m1", {"user_id": "alice", "text": "ok", "tags": ["t"]})
    assert await fallback.get_memory("m1") == {
        "user_id": "alice",
        "text": "ok",
        "tags": ["t"],
    }
    assert await fallback.get_user_memories("alice") == ["m1"]
    await fallback.close()

    with pytest.raises(ConnectionError, match="redis unavailable"):
        await create_memory_kv_store(
            "redis://127.0.0.1:1/0", cache_ttl=60, backend="redis"
        )


@pytest.mark.asyncio
async def test_job_queue_crash_recovery_backoff_fencing_and_dead_letter(tmp_path):
    queue = SQLiteJobQueue(
        str(tmp_path / "jobs.db"),
        default_max_retries=1,
        retry_backoff_seconds=5.0,
        max_backoff_seconds=60.0,
    )
    await queue.connect()
    try:
        job = await queue.enqueue("expire_memories", {"batch": 1}, max_retries=1)
        claimed = await queue.claim_next(worker_id="worker-a", lease_seconds=30)
        assert claimed is not None and claimed.id == job.id
        assert claimed.status == JobStatus.RUNNING
        # Stale fencing token/worker cannot complete the running job.
        stale = await queue.complete(
            job.id,
            result={"wrong": True},
            worker_id="worker-b",
            fencing_token=claimed.fencing_token,
        )
        assert stale is None

        # Simulate a crashed worker: stale running lease is recovered to pending.
        recovered = await queue.recover_stale_running()
        assert recovered == 1
        requeued = await queue.get_job(job.id)
        assert requeued is not None and requeued.status == JobStatus.PENDING

        second = await queue.claim_next(worker_id="worker-b", lease_seconds=30)
        assert second is not None and second.id == job.id
        now = datetime.now(timezone.utc)
        failed = await queue.fail(
            job.id,
            "provider outage",
            now=now,
            worker_id="worker-b",
            fencing_token=second.fencing_token,
        )
        assert failed is not None and failed.status == JobStatus.PENDING
        assert failed.last_error == "provider outage"
        # Exponential backoff delays retry until the scheduled run_at.
        assert await queue.claim_next(now=now, worker_id="worker-c") is None
        third = await queue.claim_next(
            now=now + timedelta(seconds=6), worker_id="worker-c"
        )
        assert third is not None and third.id == job.id
        exhausted = await queue.fail(
            job.id,
            "still unavailable",
            now=now + timedelta(seconds=6),
            worker_id="worker-c",
            fencing_token=third.fencing_token,
        )
        assert exhausted is not None and exhausted.status == JobStatus.FAILED
        dead = await queue.move_to_dead_letter(job.id, reason="triage")
        assert dead is not None and dead.status == JobStatus.DEAD_LETTER
        revived = await queue.requeue_dead_letter(job.id)
        assert revived is not None and revived.status == JobStatus.PENDING
        assert revived.attempts == 0

        # Bounded claim/backpressure: each claim only returns one due job and
        # leaves the rest pending for later workers.
        await queue.enqueue(
            "expire_memories", {"batch": 2}, max_retries=1, priority=5
        )
        top = await queue.claim_next(worker_id="worker-d")
        assert top is not None
        pending_count = sum(
            1
            for row in await queue.list_jobs(status=JobStatus.PENDING, limit=20)
        )
        assert pending_count >= 1
    finally:
        await queue.close()


def test_backup_restore_checksum_rejection_and_deployment_compose_compatibility(tmp_path):
    auth_path = tmp_path / "auth.db"
    config = SimpleNamespace(
        deployment_profile="standalone",
        db_type="sqlite",
        sqlite_path=str(auth_path),
        jobs_backend="sqlite",
        jobs_sqlite_path=str(tmp_path / "jobs.db"),
        cache_backend="local",
        postgres_password="strong",
    )
    migrate_metadata(config)
    backup_dir = tmp_path / "backup"
    manifest = backup_metadata(auth_path, None, backup_dir)
    assert manifest["kind"] == "hippocampai-metadata-backup"
    (backup_dir / "auth.db").write_bytes(b"corrupted backup")
    with pytest.raises(RestoreError, match="Checksum mismatch"):
        restore_metadata(backup_dir, auth_path, None, force=True)
    # Existing live database is untouched by rejected restore.
    conn = sqlite3.connect(auth_path)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()

    # Core Compose stack declares the distributed profile and required services;
    # its env configuration parses to a valid deployment profile.
    compose = yaml.safe_load(Path("compose.core.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"hippocampai", "postgres", "redis", "qdrant"} <= set(services)
    api_env = services["hippocampai"]["environment"]
    assert api_env["DEPLOYMENT_PROFILE"] == "distributed"
    assert api_env["DB_TYPE"] == "postgres"
    assert api_env["CACHE_BACKEND"] == "redis"
    env = {
        "DEPLOYMENT_PROFILE": "distributed",
        "DB_TYPE": "postgres",
        "CACHE_BACKEND": "redis",
        "JOBS_BACKEND": "sqlite",
        "SQLITE_PATH": str(tmp_path / "distributed_auth.db"),
        "JOBS_SQLITE_PATH": str(tmp_path / "distributed_jobs.db"),
        "POSTGRES_PASSWORD": "strong-secret",
    }
    parsed = Config(_env_file=None, **env)
    report = validate_deployment_profile(parsed)
    assert report.valid is True
    assert report.resolved == "distributed"


def test_otlp_metrics_payload_conversion_and_exporter(monkeypatch):
    text = "\n".join(
        [
            "# TYPE hippocampai_http_requests_total counter",
            'hippocampai_http_requests_total{method="GET",status="200"} 5',
            "# TYPE hippocampai_cache_hit_rate gauge",
            'hippocampai_cache_hit_rate{cache_type="bm25"} 0.75',
            "# TYPE hippocampai_search_duration_seconds histogram",
            'hippocampai_search_duration_seconds_bucket{search_type="hybrid",le="0.1"} 2',
            'hippocampai_search_duration_seconds_bucket{search_type="hybrid",le="+Inf"} 3',
            'hippocampai_search_duration_seconds_sum{search_type="hybrid"} 0.5',
            'hippocampai_search_duration_seconds_count{search_type="hybrid"} 3',
        ]
    )
    payload = prometheus_text_to_otlp_metrics(
        text, service_name="hippocampai-test", service_version="1.2.3"
    )
    resource = payload["resourceMetrics"][0]["resource"]["attributes"]
    assert {"key": "service.name", "value": {"stringValue": "hippocampai-test"}} in resource
    metrics = payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    by_name = {metric["name"]: metric for metric in metrics}
    assert "sum" in by_name["hippocampai_http_requests_total"]
    assert by_name["hippocampai_http_requests_total"]["sum"]["isMonotonic"] is True
    counter_point = by_name["hippocampai_http_requests_total"]["sum"]["dataPoints"][0]
    assert counter_point["asDouble"] == 5.0
    attrs = {item["key"]: item["value"] for item in counter_point["attributes"]}
    assert attrs["method"] == {"stringValue": "GET"}
    assert by_name["hippocampai_cache_hit_rate"]["gauge"]["dataPoints"][0]["asDouble"] == 0.75
    histogram = by_name["hippocampai_search_duration_seconds"]["histogram"]
    point = histogram["dataPoints"][0]
    assert point["count"] == 3
    assert point["sum"] == 0.5
    assert point["explicitBounds"] == [0.1]
    assert point["bucketCounts"] == [2, 1]

    assert normalize_otlp_metrics_endpoint("http://collector:4318") == (
        "http://collector:4318/v1/metrics"
    )
    assert normalize_otlp_metrics_endpoint("http://collector:4318/v1/traces") == (
        "http://collector:4318/v1/metrics"
    )

    calls: dict = {}

    class _Response:
        def raise_for_status(self):
            return None

    def fake_post(url, *, json=None, headers=None, timeout=None):
        calls.update({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _Response()

    monkeypatch.setattr("hippocampai.telemetry_export.httpx.post", fake_post)
    response = export_metrics_otlp(
        text, endpoint="http://collector:4318", headers={"X-Tenant": "test"}
    )
    assert response is not None
    assert calls["url"] == "http://collector:4318/v1/metrics"
    assert calls["headers"]["Content-Type"] == "application/json"
    assert calls["headers"]["X-Tenant"] == "test"
    assert calls["json"]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="OTLP metrics endpoint is required"):
        export_metrics_otlp(text)


def test_security_allowlist_contains_only_documented_advisory_ids():
    lines = [
        line.strip()
        for line in Path(".pip-audit-ignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines
    assert all(
        line.startswith(("CVE-", "PYSEC-", "GHSA-")) and "*" not in line for line in lines
    )
    workflow = Path(".github/workflows/security.yml").read_text(encoding="utf-8")
    assert "Gitleaks (blocking; scan history)" in workflow
    assert "Python dependency audit (blocking with documented allowlist)" in workflow
    assert "exit-code: '1'" in workflow
    assert "--gitleaks-ignore-path .gitleaksignore" in workflow

def test_otlp_metrics_preserve_zero_failure_labels_reject_non_finite_and_redact_secrets(
    monkeypatch,
):
    secret = "sk-live-" + "ABCDEFGH1234567890"
    bearer_secret = "Bearer " + "super-secret-token-123456"
    text = "\n".join(
        [
            "# TYPE hippocampai_cache_hit_rate gauge",
            'hippocampai_cache_hit_rate{cache_type="bm25",status="ok"} 0',
            'hippocampai_cache_hit_rate{cache_type="query",status="failure"} 0',
            'hippocampai_cache_hit_rate{cache_type="broken",status="error"} NaN',
            'hippocampai_cache_hit_rate{cache_type="overflow",status="error"} +Inf',
            "# TYPE hippocampai_degraded_requests_total counter",
            'hippocampai_degraded_requests_total{status="failure",api_key="'
            + secret
            + '",note="'
            + bearer_secret
            + '"} 0',
            "# TYPE hippocampai_span_index_sync_duration_seconds histogram",
            'hippocampai_span_index_sync_duration_seconds_bucket{scope="facts",'
            'result="failure",le="+Inf"} 0',
            'hippocampai_span_index_sync_duration_seconds_sum{scope="facts",'
            'result="failure"} 0',
            'hippocampai_span_index_sync_duration_seconds_count{scope="facts",'
            'result="failure"} 0',
        ]
    )
    payload = prometheus_text_to_otlp_metrics(
        text,
        service_name="hippocampai-test",
        extra_resource_attributes={
            "deployment.owner": "alice@example.com",
            "api_key": secret,
            "note": bearer_secret,
        },
    )
    serialized = json.dumps(payload)
    assert secret not in serialized
    assert "super-secret-token-123456" not in serialized
    resource = {
        item["key"]: item["value"]
        for item in payload["resourceMetrics"][0]["resource"]["attributes"]
    }
    assert resource["api_key"]["stringValue"] == "[REDACTED]"
    assert resource["deployment.owner"]["stringValue"] == "alice@example.com"
    metrics = payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    by_name = {metric["name"]: metric for metric in metrics}
    assert "hippocampai_cache_hit_rate" in by_name
    gauge_points = by_name["hippocampai_cache_hit_rate"]["gauge"]["dataPoints"]
    labels = [
        {item["key"]: item["value"].get("stringValue") for item in point["attributes"]}
        for point in gauge_points
    ]
    assert {"cache_type": "bm25", "status": "ok"} in labels
    assert {"cache_type": "query", "status": "failure"} in labels
    assert all(label["cache_type"] not in {"broken", "overflow"} for label in labels)
    assert all(point["asDouble"] == 0.0 for point in gauge_points)
    counter = by_name["hippocampai_degraded_requests_total"]["sum"]
    assert counter["dataPoints"][0]["asDouble"] == 0.0
    counter_attrs = {
        item["key"]: item["value"].get("stringValue")
        for item in counter["dataPoints"][0]["attributes"]
    }
    assert counter_attrs["status"] == "failure"
    assert counter_attrs["api_key"] == "[REDACTED]"
    histogram_points = by_name["hippocampai_span_index_sync_duration_seconds"]["histogram"][
        "dataPoints"
    ]
    assert len(histogram_points) == 1
    assert histogram_points[0]["count"] == 0
    assert histogram_points[0]["bucketCounts"] == [0]
    histogram_attrs = {
        item["key"]: item["value"].get("stringValue")
        for item in histogram_points[0]["attributes"]
    }
    assert histogram_attrs == {"scope": "facts", "result": "failure"}


def test_otlp_metrics_dependency_free_parser_fallback(monkeypatch):
    import prometheus_client.parser as parser_module

    def broken_parser(_text):
        raise RuntimeError("parser unavailable")

    monkeypatch.setattr(parser_module, "text_string_to_metric_families", broken_parser)
    text = "\n".join(
        [
            "# TYPE hippocampai_http_requests_total counter",
            'hippocampai_http_requests_total{method="GET",status="failure"} 0',
            "# TYPE hippocampai_cache_hit_rate gauge",
            'hippocampai_cache_hit_rate{cache_type="bm25"} 0',
            "# TYPE hippocampai_search_duration_seconds histogram",
            'hippocampai_search_duration_seconds_bucket{search_type="hybrid",le="0.1"} 1',
            'hippocampai_search_duration_seconds_bucket{search_type="hybrid",le="+Inf"} 2',
            'hippocampai_search_duration_seconds_sum{search_type="hybrid"} 0.3',
            'hippocampai_search_duration_seconds_count{search_type="hybrid"} 2',
            'malformed_series{broken="quote} not-a-number',
            'hippocampai_cache_hit_rate{cache_type="bad"} NaN',
        ]
    )
    payload = prometheus_text_to_otlp_metrics(text)
    metrics = payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    by_name = {metric["name"]: metric for metric in metrics}
    assert by_name["hippocampai_http_requests_total"]["sum"]["isMonotonic"] is True
    assert by_name["hippocampai_http_requests_total"]["sum"]["dataPoints"][0]["asDouble"] == 0.0
    gauge_points = by_name["hippocampai_cache_hit_rate"]["gauge"]["dataPoints"]
    assert [point["asDouble"] for point in gauge_points] == [0.0]
    histogram = by_name["hippocampai_search_duration_seconds"]["histogram"]
    point = histogram["dataPoints"][0]
    assert point["count"] == 2
    assert point["bucketCounts"] == [1, 1]
    assert point["explicitBounds"] == [0.1]


def test_client_export_metrics_otlp_uses_live_registry(monkeypatch):
    from hippocampai.client import MemoryClient
    from hippocampai.monitoring import prometheus_metrics as metrics_module

    metrics_module.observe_retrieval_candidates("vector", 3)
    captured: dict = {}

    class _Response:
        def raise_for_status(self):
            return None

    def fake_post(url, *, json=None, headers=None, timeout=None):
        captured.update({"url": url, "json": json, "headers": headers})
        return _Response()

    monkeypatch.setattr("hippocampai.telemetry_export.httpx.post", fake_post)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_METRICS_HEADERS",
        "X-Collector-Token=collector-token-not-a-user-secret",
    )
    fake_client = SimpleNamespace(
        config=SimpleNamespace(version="test", embed_model_version="1"),
    )
    fake_client.export_metrics_otlp = MemoryClient.export_metrics_otlp.__get__(
        fake_client, type(fake_client)
    )
    fake_client.export_metrics_otlp(endpoint="http://collector:4318")
    assert captured["url"] == "http://collector:4318/v1/metrics"
    assert captured["headers"]["X-Collector-Token"] == "collector-token-not-a-user-secret"
    metrics = captured["json"]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    assert any("hippocampai_retrieval_candidates" in metric["name"] for metric in metrics)
    resource = {
        item["key"]: item["value"]
        for item in captured["json"]["resourceMetrics"][0]["resource"]["attributes"]
    }
    assert resource["service.version"]["stringValue"] == "test"


def test_span_sync_scheduler_queue_is_bounded_with_priority_backpressure():
    from hippocampai.hierarchy.span_index import _SpanSyncScheduler

    scheduler = _SpanSyncScheduler(max_queue=1, max_batches=1, step_budget_seconds=0.05)
    started = threading.Event()
    release = threading.Event()
    completed: list[str] = []

    def blocker():
        started.set()
        release.wait(timeout=5.0)
        completed.append("blocker")
        return {}

    try:
        first = scheduler.submit("blocker", 100, blocker)
        assert first["scheduled"] is True
        assert started.wait(timeout=5.0)
        low = scheduler.submit("scope-low", 1, lambda: completed.append("low") or {})
        high = scheduler.submit("scope-high", 5, lambda: completed.append("high") or {})
        assert low["scheduled"] is True
        assert high["scheduled"] is True
        dropped = scheduler.submit("scope-new-low", 1, lambda: completed.append("new") or {})
        assert dropped["dropped_scope"] is True
        coalesced = scheduler.submit("scope-high", 5, lambda: {})
        assert coalesced["coalesced"] is True
        status = scheduler.status()
        assert status["queued"] == 1
        assert status["max_queue"] == 1
        assert status["dropped"] == 2
    finally:
        release.set()
    assert scheduler.wait_until_idle(timeout=5.0)
    status = scheduler.status()
    assert status["completed"] == 2
    assert "high" in completed and "low" not in completed and "new" not in completed
    scheduler.shutdown()


def test_sqlite_mutation_store_restart_durability_and_idempotent_replay(tmp_path):
    path = str(tmp_path / "mutations.db")
    store = MutationStore(path)
    record, created = store.begin_operation(
        user_id="alice",
        memory_id="mem-1",
        operation="create",
        payload={"text": "durable note"},
        idempotency_key="create-1",
        claim_owner="worker-a",
        lease_seconds=60.0,
    )
    assert created is True
    completed = store.complete_operation(
        record.operation_id,
        result={"id": "mem-1"},
        mark_version={
            "memory_id": "mem-1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
        fencing_token=record.fencing_token,
        owner="worker-a",
    )
    assert completed is not None
    assert completed.status == "completed"
    assert store.get_current_version("mem-1") == 1
    pending, pending_created = store.begin_operation(
        user_id="alice",
        memory_id="mem-2",
        operation="update",
        payload={"text": "crash mid-write"},
        idempotency_key="update-2",
    )
    assert pending_created is True
    store.add_tombstone("forgotten-1", "alice", reason="hard_forget")

    # Simulate a process crash/restart by constructing a fresh store on the DB.
    restarted = MutationStore(path)
    replay = restarted.get_operation_by_idempotency("alice", "create-1")
    assert replay is not None
    assert replay.operation_id == record.operation_id
    assert replay.status == "completed"
    repeated, created_again = restarted.begin_operation(
        user_id="alice",
        memory_id="mem-1",
        operation="create",
        payload={"text": "durable note"},
        idempotency_key="create-1",
        claim_owner="worker-b",
        lease_seconds=60.0,
    )
    assert created_again is False
    assert repeated.operation_id == record.operation_id
    assert repeated.result == {"id": "mem-1"}
    # Re-completing must not advance the generation.
    restarted.complete_operation(
        record.operation_id,
        result={"id": "mem-1"},
        fencing_token=record.fencing_token,
        owner="worker-a",
    )
    assert restarted.get_current_version("mem-1") == 1
    # Pending intent and tombstone both survive restart.
    pending_after = restarted.get_operation_by_idempotency("alice", "update-2")
    assert pending_after is not None and pending_after.status == "pending"
    assert restarted.is_tombstoned("forgotten-1") is True
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()


@pytest.mark.asyncio
async def test_auth_runtime_degrades_without_pg_or_fails_closed_when_required(monkeypatch):
    from hippocampai.api import runtime
    from hippocampai.auth import db as auth_db

    async def failing_pool(**kwargs):
        raise ConnectionError("postgres unavailable")

    monkeypatch.setattr(auth_db, "create_db_pool", failing_pool)
    monkeypatch.setattr(runtime, "configure_websocket_runtime", lambda app: None)
    config = Config(
        _env_file=None,
        deployment_profile="distributed",
        db_type="postgres",
        cache_backend="redis",
        postgres_password="strong-secret",
        sqlite_path=":memory:",
        jobs_sqlite_path=":memory:",
    )
    app = SimpleNamespace(state=SimpleNamespace())

    monkeypatch.setenv("USER_AUTH_ENABLED", "false")
    flag = await runtime.initialize_auth_runtime(app, config)
    assert flag is False
    assert app.state.auth_service is None
    assert app.state.rate_limiter is None
    assert app.state.login_limiter is None

    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app_required = SimpleNamespace(state=SimpleNamespace())
    with pytest.raises(RuntimeError, match="Required authentication backend is unavailable"):
        await runtime.initialize_auth_runtime(app_required, config)


@pytest.mark.asyncio
async def test_async_service_continues_when_redis_outage_occurs_mid_flight(tmp_path, monkeypatch, caplog):
    import re
    import zlib

    from qdrant_client import QdrantClient

    from hippocampai.services.memory_service import MemoryManagementService
    from hippocampai.vector.qdrant_store import QdrantStore

    class _WordEmbedder:
        dimension = 384

        def encode_single(self, text):
            words = re.findall(r"\w+", text.lower())
            vector = np.zeros(384, dtype=np.float32)
            for word in words:
                vector[zlib.crc32(word.encode()) % 384] += 1
            return vector / (np.linalg.norm(vector) or 1)

        def encode(self, texts):
            return np.array([self.encode_single(text) for text in texts])

    class _Reranker:
        def __init__(self, *args, **kwargs):
            pass

        def rerank(self, query, candidates, top_k):
            return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]

    qdrant_client = QdrantClient(":memory:")
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: qdrant_client,
    )
    token = str(abs(hash(str(tmp_path))))[-6:]
    qdrant = QdrantStore(
        collection_facts=f"p69_facts_{token}",
        collection_prefs=f"p69_prefs_{token}",
        dimension=384,
    )
    service = MemoryManagementService(
        qdrant_store=qdrant,
        embedder=_WordEmbedder(),
        reranker=_Reranker(),
        redis_store=LocalMemoryKVStore(cache_ttl=60),
        enable_conflict_resolution=False,
    )
    await service.redis.connect()
    # Healthy cache deletion removes both the cached record and version key;
    # regression guard against recursive/self-referential cache cleanup.
    healthy = await service.create_memory(
        text="Alice keeps a temporary violet telescope note",
        user_id="alice",
        importance=4.0,
        check_duplicate=False,
    )
    assert await service.redis.get_memory(healthy.id) is not None
    assert await service.delete_memory(healthy.id, user_id="alice") is True
    assert await service.redis.get_memory(healthy.id) is None
    assert await service.get_memory(healthy.id, track_access=False) is None

    memory = await service.create_memory(
        text="Alice keeps the violet telescope in Raleigh",
        user_id="alice",
        importance=6.0,
        check_duplicate=False,
    )

    async def fail(operation):
        raise ConnectionError(f"redis unavailable during {operation}")

    store = service.redis.store
    monkeypatch.setattr(store, "get", lambda key: fail("get"))
    monkeypatch.setattr(store, "set", lambda key, value, ttl_seconds=None: fail("set"))
    monkeypatch.setattr(store, "incr", lambda key: fail("incr"))
    monkeypatch.setattr(store, "delete", lambda key: fail("delete"))
    monkeypatch.setattr(store, "sadd", lambda key, *values: fail("sadd"))
    monkeypatch.setattr(store, "smembers", lambda key: fail("smembers"))

    # Writes and reads continue against Qdrant/SQLite lexical stores; the
    # disposable cache is bypassed and the outage is logged only once.
    created_during_outage = await service.create_memory(
        text="Alice also keeps a brass compass in Raleigh",
        user_id="alice",
        importance=5.0,
        check_duplicate=False,
    )
    assert created_during_outage.id
    fetched = await service.get_memory(created_during_outage.id, track_access=False)
    assert fetched is not None
    assert fetched.text == "Alice also keeps a brass compass in Raleigh"
    results = await service.recall_memories(
        query="Where is the brass compass?",
        user_id="alice",
        k=3,
    )
    assert any("brass compass" in result.memory.text for result in results)
    updated = await service.update_memory(
        created_during_outage.id,
        text="Alice keeps the brass compass in Durham",
    )
    assert updated is not None
    assert await service.delete_memory(memory.id, user_id="alice") is True
    assert "continuing with durable/vector fallback" in caplog.text
    assert await service.get_memory(memory.id, track_access=False) is None
    await service.redis.close()
