"""Phase 97 load-tier runner unit tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bench.loadtest import phase97_load_tiers as load_tiers

pytestmark = pytest.mark.unit


def test_parse_cpu_time_and_percentile_helpers():
    assert load_tiers._parse_cpu_time("0:01.50") == 1.5
    assert load_tiers._parse_cpu_time("1:02:03") == 3723.0
    assert load_tiers._parse_cpu_time("bad") == 0.0
    assert load_tiers._percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert load_tiers._percentile([10.0], 99) == 10.0


def test_scrape_cache_metrics_sums_workers_and_reports_availability(monkeypatch):
    bodies = {
        "http://w1/metrics": (
            'hippocampai_cache_hits_total{cache_type="query"} 3.0\n'
            'hippocampai_cache_misses_total{cache_type="query"} 1.0\n'
            'hippocampai_cache_hits_total{cache_type="memory"} 9.0\n'
        ),
        "http://w2/metrics": (
            'hippocampai_cache_hits_total{cache_type="query"} 4.0\n'
            'hippocampai_cache_misses_total{cache_type="query"} 2.0\n'
        ),
    }

    def fake_get(url: str, timeout: float = 0):
        return SimpleNamespace(status_code=200, text=bodies.get(url, ""))

    monkeypatch.setattr(load_tiers.requests, "get", fake_get)
    metrics = load_tiers._scrape_cache_metrics(["http://w1", "http://w2", "http://missing/metrics"])
    assert metrics["hits"] == 7.0
    assert metrics["misses"] == 3.0
    assert metrics["available"] == 1.0


def test_load_runner_requires_explicit_measured_tiers():
    # 1M/10M are represented by separate blocked artifacts, not accepted tiers.
    try:
        load_tiers.main(["--tier", "1000000", "--output-dir", "/tmp/unused"])
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover - argparse should reject unsupported tier
        raise AssertionError("1M tier must not be accepted as a local measured run")
