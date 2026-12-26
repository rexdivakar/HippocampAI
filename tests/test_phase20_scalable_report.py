"""Tests for the Phase 20 scalable benchmark report renderer."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.render_phase20_scalable_report import render_report

pytestmark = pytest.mark.unit


def _sample_report() -> dict:
    cache = []
    for tenants in (4, 8, 16):
        legacy = tenants * 2 * 6
        cache.append(
            {
                "tenants": tenants,
                "memories_per_tenant": 500,
                "documents": tenants * 500,
                "queries": tenants * 5,
                "scroll_passes": tenants * 2,
                "legacy_scroll_passes": legacy,
                "rebuild_reduction_pct": round(100 * (1 - (tenants * 2) / legacy), 1),
                "cached_tenant_cache_size": tenants,
                "first_build_ms": {"mean": 2.5, "p95": 3.0},
                "cached_query_ms": {"mean": 0.95, "p50": 0.9, "p95": 1.1},
                "queries_per_second": 1000.0 - tenants * 10,
            }
        )
    scale = []
    for memories in (250, 500, 1000, 2000):
        scale.append(
            {
                "tenants": 8,
                "memories_per_tenant": memories,
                "documents": 8 * memories,
                "queries": 40,
                "scroll_passes": 16,
                "cached_tenant_cache_size": 8,
                "first_build_ms": {"mean": 8.0, "p95": 9.0},
                "cached_query_ms": {
                    "mean": 0.8 + memories / 2000,
                    "p50": 0.8,
                    "p95": 1.1 + memories / 2000,
                },
                "queries_per_second": 120000 / (memories + 100),
            }
        )
    return {
        "workload": "synthetic in-memory keyword retrieval with bounded per-tenant BM25 cache",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": "a" * 40,
        "run_url": "https://github.com/rexdivakar/HippocampAI/actions/runs/1",
        "disclaimer": "Synthetic BM25-cache microbenchmark.",
        "cache_by_tenants": cache,
        "scale_by_corpus": scale,
    }


def test_render_report_produces_valid_svg_graphs_and_json(tmp_path: Path) -> None:
    output = tmp_path / "public"
    render_report(_sample_report(), output, "a" * 40, "123456")
    for name in (
        "phase20-cache-rebuilds.svg",
        "phase20-query-latency.svg",
        "phase20-throughput.svg",
    ):
        content = (output / name).read_text()
        root = ET.fromstring(content)
        assert root.tag.endswith("svg")
        assert "Synthetic in-memory BM25 microbenchmark" in content
    assert (
        "Legacy: rebuild every tenant switch" in (output / "phase20-cache-rebuilds.svg").read_text()
    )
    assert "P95 cached query" in (output / "phase20-query-latency.svg").read_text()
    assert "Queries / second" in (output / "phase20-throughput.svg").read_text()

    clean = json.loads((output / "phase20-scalable-retrieval.json").read_text())
    assert clean["commit"] == "a" * 40
    assert clean["run_url"].endswith("/123456")
    assert len(clean["cache_by_tenants"]) == 3
    assert len(clean["scale_by_corpus"]) == 4


def test_render_report_rejects_invalid_metadata_and_matrix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid commit"):
        render_report(_sample_report(), tmp_path, "not-a-sha", "123")
    report = _sample_report()
    report["scale_by_corpus"][0]["scroll_passes"] = -1
    with pytest.raises(ValueError, match="Invalid scroll_passes"):
        render_report(report, tmp_path, "a" * 40, "123")
    report = _sample_report()
    report["cache_by_tenants"][0]["cached_tenant_cache_size"] = 1
    with pytest.raises(ValueError, match="Cache size/isolation mismatch"):
        render_report(report, tmp_path, "a" * 40, "123")
