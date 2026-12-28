"""Tests for Phase 47/57 observability Prometheus metrics helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from prometheus_client import REGISTRY, generate_latest

import hippocampai.monitoring.prometheus_metrics as metrics_module

pytestmark = pytest.mark.unit


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    value = REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if value is None else float(value)


def test_observe_span_index_status_updates_gauges():
    status = {
        "ready": False,
        "backend": "qdrant",
        "scopes": {
            "facts": {
                "ready": False,
                "pending": 3,
                "failed": 2,
                "dead_letter": 2,
                "write_version_lag": 5,
            },
            "prefs": {
                "ready": True,
                "pending": 0,
                "failed": 0,
                "dead_letter": 0,
                "write_version_lag": 0,
            },
        },
    }
    metrics_module.observe_span_index_status(status)

    assert _sample("hippocampai_span_index_ready", {"scope": "facts"}) == 0.0
    assert _sample("hippocampai_span_index_ready", {"scope": "prefs"}) == 1.0
    assert _sample("hippocampai_span_index_ready", {"scope": "all"}) == 0.0
    assert _sample("hippocampai_span_index_outbox_pending", {"scope": "facts"}) == 3.0
    assert _sample("hippocampai_span_index_outbox_pending", {"scope": "prefs"}) == 0.0
    assert _sample("hippocampai_span_index_outbox_pending", {"scope": "all"}) == 3.0
    assert _sample("hippocampai_span_index_outbox_failed", {"scope": "facts"}) == 2.0
    assert _sample("hippocampai_span_index_outbox_failed", {"scope": "all"}) == 2.0
    assert _sample("hippocampai_span_index_checkpoint_lag", {"scope": "facts"}) == 5.0
    assert _sample("hippocampai_span_index_checkpoint_lag", {"scope": "all"}) == 5.0


def test_observe_span_index_status_accepts_single_scope_status():
    metrics_module.observe_span_index_status(
        {
            "collection": "facts",
            "ready": True,
            "pending": 0,
            "failed": 0,
            "write_version_lag": 0,
        }
    )
    assert _sample("hippocampai_span_index_ready", {"scope": "facts"}) == 1.0
    assert _sample("hippocampai_span_index_outbox_pending", {"scope": "facts"}) == 0.0
    assert _sample("hippocampai_span_index_outbox_failed", {"scope": "facts"}) == 0.0
    assert _sample("hippocampai_span_index_checkpoint_lag", {"scope": "facts"}) == 0.0

    metrics_module.observe_span_index_outbox_counts(
        {"pending": 4, "failed": 1, "dead_letter": 1}, scope="prefs"
    )
    assert _sample("hippocampai_span_index_outbox_pending", {"scope": "prefs"}) == 4.0
    assert _sample("hippocampai_span_index_outbox_failed", {"scope": "prefs"}) == 1.0


def test_helpers_tolerate_missing_and_invalid_values(monkeypatch):
    class BrokenMetric:
        def labels(self, **kwargs):
            raise RuntimeError("metrics backend unavailable")

    monkeypatch.setattr(metrics_module, "span_index_ready", None)
    monkeypatch.setattr(metrics_module, "span_index_outbox_pending", BrokenMetric())
    monkeypatch.setattr(metrics_module, "span_index_sync_duration_seconds", BrokenMetric())
    monkeypatch.setattr(metrics_module, "memory_lifecycle_activity_total", BrokenMetric())

    for bad_status in (
        None,
        "not-a-dict",
        {},
        {"ready": "maybe"},
        {"scopes": "not-a-mapping"},
        {
            "ready": None,
            "scopes": {
                "facts": {
                    "ready": "unknown",
                    "pending": "not-a-number",
                    "failed": -1,
                    "write_version_lag": float("nan"),
                },
                "bad": "not-a-dict",
            },
        },
    ):
        metrics_module.observe_span_index_status(bad_status)

    metrics_module.observe_span_index_status({"ready": True, "scopes": []})
    metrics_module.observe_span_index_status(
        {"scopes": {"facts": {"ready": True, "pending": 2, "failed": 1, "write_version_lag": 3}}}
    )
    metrics_module.observe_span_index_sync_duration(1.0, "facts", "success")
    metrics_module.record_memory_lifecycle_activity("created", "cold", 1)
    metrics_module.observe_span_index_outbox_counts(None)
    metrics_module.observe_span_index_outbox_counts({"pending": "bad", "failed": -2})
    metrics_module.observe_span_index_sync_duration("not-a-duration", "facts", "success")
    metrics_module.observe_span_index_sync_duration(-1.0, "facts", "failed")
    metrics_module.set_span_index_rebuild_progress("facts", "not-a-number")
    metrics_module.record_retrieval_rerank_skipped(None, -1)
    metrics_module.observe_retrieval_candidates("vector", "bad")
    metrics_module.record_database_round_trip(None, None, None, "bad")
    metrics_module.observe_retrieval_cache_access("query", None)
    metrics_module.observe_ingestion_searchable_delay("bad", "fact", "success")
    metrics_module.record_memory_lifecycle_activity("deleted", "cold", -1)
    metrics_module.record_deletion_verification_failure("verified", "other", "bad")


def test_retrieval_database_ingestion_lifecycle_and_deletion_metrics():
    rerank_before = _sample(
        "hippocampai_retrieval_rerank_skipped_total", {"reason": "deadline_timeout"}
    )
    metrics_module.record_retrieval_rerank_skipped("timeout")
    metrics_module.record_retrieval_rerank_skipped("timeout")
    assert (
        _sample("hippocampai_retrieval_rerank_skipped_total", {"reason": "deadline_timeout"})
        - rerank_before
        == 2.0
    )

    candidates_count_before = _sample(
        "hippocampai_retrieval_candidates_count_count", {"stage": "vector"}
    )
    candidates_sum_before = _sample(
        "hippocampai_retrieval_candidates_count_sum", {"stage": "vector"}
    )
    metrics_module.observe_retrieval_candidates("vector_search", 25)
    assert (
        _sample("hippocampai_retrieval_candidates_count_count", {"stage": "vector"})
        - candidates_count_before
        == 1.0
    )
    assert (
        _sample("hippocampai_retrieval_candidates_count_sum", {"stage": "vector"})
        - candidates_sum_before
        == 25.0
    )

    db_labels = {"backend": "qdrant", "operation": "search", "status": "success"}
    db_before = _sample("hippocampai_database_round_trips_total", db_labels)
    metrics_module.record_database_round_trip("qdrant", "search", "success", 3)
    assert _sample("hippocampai_database_round_trips_total", db_labels) - db_before == 3.0

    cache_before = _sample("hippocampai_cache_hits_total", {"cache_type": "query"})
    metrics_module.observe_retrieval_cache_access("query", True)
    assert _sample("hippocampai_cache_hits_total", {"cache_type": "query"}) - cache_before == 1.0
    miss_before = _sample("hippocampai_cache_misses_total", {"cache_type": "query"})
    metrics_module.observe_retrieval_cache_access("query", False)
    assert _sample("hippocampai_cache_misses_total", {"cache_type": "query"}) - miss_before == 1.0

    ingestion_labels = {"memory_type": "fact", "status": "success"}
    delay_count_before = _sample(
        "hippocampai_ingestion_searchable_delay_seconds_count", ingestion_labels
    )
    delay_sum_before = _sample(
        "hippocampai_ingestion_searchable_delay_seconds_sum", ingestion_labels
    )
    metrics_module.observe_ingestion_searchable_delay(1.5, "fact", "success")
    assert (
        _sample("hippocampai_ingestion_searchable_delay_seconds_count", ingestion_labels)
        - delay_count_before
        == 1.0
    )
    assert (
        _sample("hippocampai_ingestion_searchable_delay_seconds_sum", ingestion_labels)
        - delay_sum_before
        == 1.5
    )

    lifecycle_labels = {"activity": "archived", "tier": "cold"}
    lifecycle_before = _sample("hippocampai_memory_lifecycle_activity_total", lifecycle_labels)
    metrics_module.record_memory_lifecycle_activity("archived", "cold", 2)
    assert (
        _sample("hippocampai_memory_lifecycle_activity_total", lifecycle_labels) - lifecycle_before
        == 2.0
    )

    failure_labels = {"stage": "verified", "reason": "span_still_visible"}
    failure_before = _sample("hippocampai_deletion_verification_failures_total", failure_labels)
    metrics_module.record_deletion_verification_failure("verified", "span_visible")
    metrics_module.record_deletion_verification("verified", False, "span_visible")
    metrics_module.record_deletion_verification("verified", True, "span_visible")
    assert (
        _sample("hippocampai_deletion_verification_failures_total", failure_labels) - failure_before
        == 2.0
    )

    metrics_module.observe_span_index_sync_duration(0.25, "facts", "success")
    sync_labels = {"scope": "facts", "result": "success"}
    assert _sample("hippocampai_span_index_sync_duration_seconds_count", sync_labels) >= 1.0

    metrics_module.set_span_index_rebuild_progress("facts", 0.25)
    assert _sample("hippocampai_span_index_rebuild_progress", {"scope": "facts"}) == 0.25
    metrics_module.observe_span_index_rebuild_progress(2.0, "facts")
    assert _sample("hippocampai_span_index_rebuild_progress", {"scope": "facts"}) == 1.0


def test_metrics_labels_do_not_leak_raw_user_id_memory_text_or_secrets():
    raw_user = "user-secret-9f3c@example.com"
    raw_memory = "TOP SECRET MEMORY TEXT about api_key=sk-live-ABCDEFGH123456"
    raw_secret = "sk-live-ABCDEFGH123456"

    metrics_module.observe_span_index_status(
        {
            "ready": False,
            "user_id": raw_user,
            "memory_id": raw_memory,
            "text": raw_memory,
            "scopes": {
                raw_user: {
                    "ready": False,
                    "pending": 1,
                    "failed": 1,
                    "write_version_lag": 1,
                    "text": raw_memory,
                },
                "facts": {"ready": False, "pending": 1, "failed": 0, "write_version_lag": 2},
            },
        }
    )
    metrics_module.observe_span_index_outbox_counts({"pending": 1, "failed": 1}, scope=raw_user)
    metrics_module.observe_span_index_sync_duration(0.2, raw_user, raw_memory)
    metrics_module.set_span_index_rebuild_progress(raw_user, 0.5)
    metrics_module.record_retrieval_rerank_skipped(raw_memory)
    metrics_module.observe_retrieval_candidates(raw_memory, 1)
    metrics_module.record_database_round_trip(raw_memory, raw_memory, raw_memory)
    metrics_module.observe_retrieval_cache_access(raw_user, True)
    metrics_module.observe_ingestion_searchable_delay(0.1, raw_user, raw_secret)
    metrics_module.record_memory_lifecycle_activity(raw_memory, raw_user)
    metrics_module.record_deletion_verification_failure(raw_memory, raw_user)

    output = generate_latest().decode("utf-8")
    for sensitive in (raw_user, raw_memory, raw_secret):
        assert sensitive not in output

    new_metric_prefixes = (
        "hippocampai_span_index_",
        "hippocampai_retrieval_rerank_skipped_total",
        "hippocampai_retrieval_candidates_count",
        "hippocampai_database_round_trips_total",
        "hippocampai_ingestion_searchable_delay_seconds",
        "hippocampai_memory_lifecycle_activity_total",
        "hippocampai_deletion_verification_failures_total",
    )
    for line in output.splitlines():
        if line.startswith(new_metric_prefixes):
            assert "user_id=" not in line
            assert "memory_id=" not in line


def test_helpers_are_exported():
    expected = {
        "observe_span_index_status",
        "observe_span_index_outbox_counts",
        "observe_span_index_sync_duration",
        "set_span_index_rebuild_progress",
        "record_retrieval_rerank_skipped",
        "observe_retrieval_candidates",
        "record_database_round_trip",
        "observe_retrieval_cache_access",
        "observe_ingestion_searchable_delay",
        "record_memory_lifecycle_activity",
        "record_deletion_verification_failure",
        "span_index_ready",
        "span_index_checkpoint_lag",
        "span_index_outbox_pending",
        "span_index_outbox_failed",
        "span_index_rebuild_progress",
        "span_index_sync_duration_seconds",
        "retrieval_rerank_skipped_total",
        "retrieval_candidates_count",
        "database_round_trips_total",
        "ingestion_searchable_delay_seconds",
        "memory_lifecycle_activity_total",
        "deletion_verification_failures_total",
    }
    for name in expected:
        assert hasattr(metrics_module, name)
        assert name in metrics_module.__all__


def test_module_and_helpers_are_safe_without_prometheus_client():
    root = Path(__file__).resolve().parents[1]
    src = str(root / "src")
    code = f"""
import sys
sys.modules["prometheus_client"] = None
sys.path.insert(0, {src!r})
import hippocampai.monitoring.prometheus_metrics as metrics
assert metrics.PROMETHEUS_AVAILABLE is False
metrics.observe_span_index_status(
    {{
        "ready": False,
        "scopes": {{
            "facts": {{
                "ready": False,
                "pending": 2,
                "failed": 1,
                "write_version_lag": 3,
            }}
        }},
    }}
)
metrics.observe_span_index_outbox_counts({{"pending": 2, "failed": 1}})
metrics.observe_span_index_sync_duration(0.5, "facts", "failure")
metrics.set_span_index_rebuild_progress("facts", 0.5)
metrics.record_retrieval_rerank_skipped("timeout")
metrics.observe_retrieval_candidates("vector", 10)
metrics.record_database_round_trip("qdrant", "search", "success")
metrics.observe_retrieval_cache_access("query", True)
metrics.observe_ingestion_searchable_delay(0.1, "fact", "success")
metrics.record_memory_lifecycle_activity("deleted", "cold")
metrics.record_deletion_verification_failure("verified", "span_still_visible")
try:
    from hippocampai.monitoring.prometheus_metrics import get_metrics
except ImportError:
    pass
else:
    raise AssertionError("get_metrics should not be importable without prometheus_client")
"""
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stderr
