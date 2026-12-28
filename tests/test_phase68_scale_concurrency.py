"""Phase 68: local scale/concurrency profiling harness and honest blocked tiers."""

from __future__ import annotations

import json

import pytest

from bench.phase68_profile import (
    CONCURRENCY_LEVELS,
    SCALE_TIERS,
    run_concurrency_benchmark,
    run_scale_profile,
)

pytestmark = pytest.mark.unit


def test_scale_profile_measures_feasible_tiers_and_marks_stretch_blocked(tmp_path):
    payload = run_scale_profile(
        scale_tiers=(100, 400, 150),
        tenants=4,
        queries_per_tenant=2,
        concurrency_levels=(1, 4),
        concurrency_documents=100,
    )
    json.dumps(payload, sort_keys=True, allow_nan=False)
    assert payload["schema"] == "hippocampai-phase68-scale-concurrency-v1"
    assert payload["planned_scale_tiers"] == list(SCALE_TIERS)
    assert payload["measured_scale_tiers"] == [100, 400]
    assert all(row["status"] == "MEASURED" for row in payload["scale"])
    assert all(row["scroll_passes"] == row["tenants"] * 2 for row in payload["scale"])
    assert all(row["cached_query_ms"]["p50"] >= 0 for row in payload["scale"])

    blocked_by_tier = {str(row["tier"]): row for row in payload["blocked_tiers"]}
    assert "150" in blocked_by_tier  # not divisible by tenants
    assert "1000000" in blocked_by_tier and "10000000" in blocked_by_tier
    assert blocked_by_tier["1000000"]["status"] == "BLOCKED"
    assert "metrics" not in blocked_by_tier["1000000"]

    concurrency = {row["concurrency"]: row for row in payload["concurrency"]}
    assert set(concurrency) == {1, 4}
    for row in concurrency.values():
        assert row["error_count"] == 0
        assert row["isolation_failures"] == 0
        assert row["queries"] == row["concurrency"] * 20
        assert row["latency_ms"]["p95"] >= row["latency_ms"]["p50"] >= 0


def test_concurrency_profiles_cover_requested_levels():
    assert CONCURRENCY_LEVELS == (1, 10, 50, 100)
    result = run_concurrency_benchmark(
        50,
        tenants=2,
        concurrency=10,
        queries_per_worker=3,
        verify_isolation=True,
    )
    assert result["queries"] == 30
    assert result["error_count"] == 0
    assert result["isolation_failures"] == 0
    assert result["latency_ms"]["p50"] is not None
