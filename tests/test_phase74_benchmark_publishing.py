"""Manifest-driven deterministic benchmark publishing and safety tests."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import generate_readme_charts as charts  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_paths(manifest_payload: dict) -> list[str]:
    artifacts = manifest_payload["artifacts"]
    paths = []
    for group in ("native_retrieval", "controlled_baselines"):
        paths.extend(artifacts["primary"][group].values())
    paths.extend(artifacts["primary"]["diagnostics"].values())
    paths.extend(artifacts["primary"]["supporting"].values())
    paths.extend(spec["metrics"] for spec in artifacts["standalone_performance"].values())
    paths.extend(artifacts["load_scale"].values())
    return paths


def test_chart_generation_is_deterministic_and_manifest_is_portable(tmp_path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    manifest = ROOT / "bench/benchmark_manifest.json"
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    meta1 = charts.generate(ROOT, manifest, out1)
    # Touching source mtimes must not change generated output (timestamps come
    # from report provenance, not filesystem modification times).
    future = time.time() + 3600
    for raw in (
        manifest_payload["artifacts"]["primary"]["native_retrieval"]["longmemeval"],
        manifest_payload["artifacts"]["primary"]["native_retrieval"]["locomo"],
    ):
        os.utime(ROOT / raw, (future, future))
    meta2 = charts.generate(ROOT, manifest, out2)
    assert meta1 == meta2
    files1 = sorted(
        path.relative_to(out1).as_posix() for path in out1.rglob("*") if path.is_file()
    )
    files2 = sorted(
        path.relative_to(out2).as_posix() for path in out2.rglob("*") if path.is_file()
    )
    assert files1 == files2
    for name in files1:
        assert _sha256(out1 / name) == _sha256(out2 / name), name
    manifest_data = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
    assert "generated_at" not in manifest_data
    assert _artifact_paths(manifest_payload)
    primary_timestamps = []
    for raw in manifest_payload["artifacts"]["primary"]["native_retrieval"].values():
        report = json.loads((ROOT / raw).read_text(encoding="utf-8"))
        primary_timestamps.append(
            datetime.fromisoformat(report["provenance"]["timestamp"].replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
        )
    for group in ("controlled_baselines", "diagnostics"):
        for raw in manifest_payload["artifacts"]["primary"][group].values():
            report = json.loads((ROOT / raw).read_text(encoding="utf-8"))
            primary_timestamps.append(
                datetime.fromisoformat(report["provenance"]["timestamp"].replace("Z", "+00:00")).astimezone(
                    timezone.utc
                )
            )
    assert manifest_data["measurement_timestamps"]["earliest_primary"] == min(
        primary_timestamps
    ).isoformat()
    assert manifest_data["measurement_timestamps"]["latest_primary"] == max(
        primary_timestamps
    ).isoformat()
    expected_commit = json.loads(
        (ROOT / manifest_payload["artifacts"]["primary"]["native_retrieval"]["longmemeval"]).read_text(
            encoding="utf-8"
        )
    )["provenance"]["git"]["commit"]
    assert manifest_data["primary_commit"] == expected_commit
    assert manifest_data["tables"]
    assert manifest_data["sources"]["gates"] == "bench/eval/quality_gates.json"
    serialized = json.dumps(manifest_data)
    assert str(ROOT) not in serialized
    assert "/private/" not in serialized
    assert "/Users/" not in serialized
    assert all(
        not str(value).startswith("/")
        for value in manifest_data["sources"].values()
        if isinstance(value, str)
    )
    assert manifest_data["blocked_comparisons"]
    assert manifest_data["competitor_chart_emitted"] is False
    retrieval = (out1 / "retrieval-quality-light.svg").read_text(encoding="utf-8")
    assert "Recall@5" in retrieval and "LongMemEval" in retrieval and "BM25" in retrieval
    assert "Full-dataset retrieval evaluation" in retrieval
    assert "linearGradient" not in retrieval and "filter" not in retrieval
    scalability = (out1 / "scalability-tiers-light.svg").read_text(encoding="utf-8")
    assert "Unavailable" in scalability and "synthetic" in scalability.lower()
    assert "1M" in scalability and "10M" in scalability and "300 ms" in scalability
    assert "0–100%" in retrieval or "0-100%" in retrieval
    # All publication artifacts must avoid local absolute paths.
    for name in files1:
        content = (out1 / name).read_text(encoding="utf-8")
        assert "/Users/" not in content and "/private/" not in content, name


def test_manifest_validates_explicit_paths_and_rejects_unsafe_inputs(tmp_path):
    manifest = json.loads((ROOT / "bench/benchmark_manifest.json").read_text(encoding="utf-8"))
    manifest["artifacts"]["primary"]["native_retrieval"]["longmemeval"] = "/tmp/absolute.json"
    bad = tmp_path / "manifest-absolute.json"
    bad.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="repository-relative"):
        charts.load_manifest(ROOT, bad)
    manifest = json.loads((ROOT / "bench/benchmark_manifest.json").read_text(encoding="utf-8"))
    manifest["artifacts"]["primary"]["native_retrieval"]["locomo"] = (
        "docs/benchmarks/full-dataset-eval/missing.json"
    )
    missing = tmp_path / "manifest-missing.json"
    missing.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not exist"):
        charts.load_manifest(ROOT, missing)


def test_thresholds_are_read_from_quality_gate_definitions(tmp_path, monkeypatch):
    gates = json.loads((ROOT / "bench/eval/quality_gates.json").read_text(encoding="utf-8"))
    for gate in gates["gates"]:
        if gate["name"] == "longmemeval-full-targets":
            gate["metrics"]["recall_at_5"] = {"min": 0.99}
        if gate["name"] == "locomo-full-targets":
            gate["metrics"]["recall_at_5"] = {"min": 0.99}
    original_load = charts._load_json

    def fake_load(path):
        if path.resolve() == (ROOT / "bench/eval/quality_gates.json").resolve():
            return gates
        return original_load(path)

    monkeypatch.setattr(charts, "_load_json", fake_load)
    tables: dict[str, str] = {}
    charts.generate(ROOT, ROOT / "bench/benchmark_manifest.json", tmp_path / "charts", tables_out=tables)
    assert ">= 0.99" in tables["gates"]
    assert "1.0" != tables["gates"]  # table is populated
    lines = [
        line
        for line in tables["gates"].splitlines()
        if "longmemeval-full-targets" in line and "recall_at_5" in line
    ]
    assert lines and "FAIL" in lines[0]
    locomo_lines = [
        line
        for line in tables["gates"].splitlines()
        if "locomo-full-targets" in line and "recall_at_5" in line
    ]
    assert locomo_lines and "FAIL" in locomo_lines[0]


def test_required_manifest_artifacts_have_clean_provenance_and_central_gates():
    resolved = charts.load_manifest(ROOT, ROOT / "bench/benchmark_manifest.json")
    gates = json.loads(resolved["gates"].read_text(encoding="utf-8"))
    gate_names = {gate["name"] for gate in gates["gates"]}
    assert {
        "longmemeval-full-targets",
        "locomo-full-targets",
        "beir-scifact-hippocampai-full",
        "beir-scifact-bm25",
    } <= gate_names
    assert "performance_targets" in gates
    expected_version = resolved["manifest"]["provenance"]["primary"]["expected_engine_version"]
    control_version = resolved["manifest"]["provenance"]["primary"][
        "expected_control_engine_version"
    ]
    expected_commit = resolved["manifest"]["provenance"]["primary"]["expected_commit"]
    for key, path in resolved["native"].items():
        report = json.loads(path.read_text(encoding="utf-8"))
        info = charts._validate_report(
            report,
            name=key,
            allowed_classes=("full_certification",),
            expected_commit=expected_commit,
            expected_dirty=False,
            expected_engine_version=expected_version,
        )
        assert info["dirty"] is False
        assert report["provenance"]["evaluation_class"] == "full_certification"
    for key, path in resolved["controls"].items():
        report = json.loads(path.read_text(encoding="utf-8"))
        info = charts._validate_report(
            report,
            name=f"control:{key}",
            allowed_classes=("full_certification",),
            expected_commit=expected_commit,
            expected_dirty=False,
            expected_engine_version=control_version,
            is_control=True,
        )
        assert info["dirty"] is False
        assert report["provenance"]["evaluation_class"] == "full_certification"


def test_readme_uses_compact_summary_while_detailed_charts_live_on_benchmark_page():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    detailed = (
        "latency-percentiles",
        "ingestion-throughput",
        "evidence-quality",
        "scalability-tiers",
        "release-evolution",
    )
    for detailed_chart in detailed:
        assert detailed_chart not in readme
    assert "retrieval-quality-light.svg" in readme
    assert "recall-latency-pareto-light.svg" in readme
    assert "benchmark-summary.svg" not in readme
    benchmarks = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    for chart in (
        "retrieval-quality",
        "latency-percentiles",
        "ingestion-throughput",
        "evidence-quality",
        "recall-latency-pareto",
        "scalability-tiers",
        "release-evolution",
    ):
        assert f"assets/charts/{chart}-light.svg" in benchmarks
        assert f"assets/charts/{chart}-dark.svg" in benchmarks
