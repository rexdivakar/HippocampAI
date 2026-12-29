"""Phase 74 regressions: manifest-driven deterministic benchmark publishing."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import generate_readme_charts as charts  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_chart_generation_is_deterministic_and_manifest_is_portable(tmp_path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    manifest = ROOT / "bench/benchmark_manifest.json"
    meta1 = charts.generate(ROOT, manifest, out1)
    # Touching source mtimes must not change generated output (timestamps come
    # from report provenance, not filesystem modification times).
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    future = time.time() + 3600
    for raw in (
        manifest_payload["artifacts"]["longmemeval"],
        manifest_payload["artifacts"]["locomo"],
    ):
        os.utime(ROOT / raw, (future, future))
    meta2 = charts.generate(ROOT, manifest, out2)
    assert meta1 == meta2
    files = sorted(path.name for path in out1.iterdir())
    assert files == sorted(path.name for path in out2.iterdir())
    for name in files:
        assert _sha256(out1 / name) == _sha256(out2 / name), name
    manifest_data = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
    assert "generated_at" not in manifest_data
    from datetime import datetime

    artifact_paths = [
        manifest_payload["artifacts"][key]
        for key in ("longmemeval", "locomo", "beir_native")
    ]
    for group in ("baselines", "additional_beir", "memoryagentbench"):
        artifact_paths.extend(manifest_payload["artifacts"].get(group, {}).values())
    timestamps = [
        json.loads((ROOT / raw).read_text(encoding="utf-8"))["provenance"]["timestamp"]
        for raw in artifact_paths
    ]
    expected_timestamp = max(
        datetime.fromisoformat(value.replace("Z", "+00:00")) for value in timestamps
    ).isoformat()
    assert manifest_data["measurement_timestamp"] == expected_timestamp
    expected_commit = json.loads(
        (ROOT / manifest_payload["artifacts"]["longmemeval"]).read_text(encoding="utf-8")
    )["provenance"]["git"]["commit"]
    assert manifest_data["commit"] == expected_commit
    assert manifest_data["tables"]
    assert manifest_data["sources"]["quality_gates"] == "bench/eval/quality_gates.json"
    serialized = json.dumps(manifest_data)
    assert str(ROOT) not in serialized
    assert "/private/" not in serialized
    assert all(not str(value).startswith("/") for value in manifest_data["sources"].values() if isinstance(value, str))
    assert manifest_data["blocked_comparisons"]
    summary = (out1 / "benchmark-summary.svg").read_text(encoding="utf-8")
    assert "retrieval-only" in summary
    assert "not end-to-end answer accuracy" in summary
    assert "BLOCKED" in summary
    assert "LongMemEval" in summary and "LoCoMo" in summary and "BEIR SciFact" in summary
    assert "FAIL" in summary and "PASS" in summary


def test_manifest_validates_explicit_paths_and_rejects_unsafe_inputs(tmp_path):
    manifest = json.loads((ROOT / "bench/benchmark_manifest.json").read_text(encoding="utf-8"))
    manifest["artifacts"]["longmemeval"] = "/tmp/absolute.json"
    bad = tmp_path / "manifest-absolute.json"
    bad.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="repository-relative"):
        charts.load_manifest(ROOT, bad)
    manifest = json.loads((ROOT / "bench/benchmark_manifest.json").read_text(encoding="utf-8"))
    manifest["artifacts"]["locomo"] = "docs/benchmarks/phase62-70-certification/missing.json"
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
    out = tmp_path / "charts"
    charts.generate(ROOT, ROOT / "bench/benchmark_manifest.json", out)
    summary = (out / "benchmark-summary.svg").read_text(encoding="utf-8")
    assert "99.0%" in summary
    assert "FAIL" in summary


def test_required_manifest_artifacts_have_clean_provenance_and_central_gates():
    manifest = charts.load_manifest(ROOT, ROOT / "bench/benchmark_manifest.json")
    gates = json.loads(manifest["gates"].read_text(encoding="utf-8"))
    gate_names = {gate["name"] for gate in gates["gates"]}
    assert {
        "longmemeval-full-targets",
        "locomo-full-targets",
        "beir-scifact-hippocampai-full",
        "beir-scifact-bm25",
    } <= gate_names
    assert "performance_targets" in gates
    for key in ("longmemeval", "locomo", "beir_native"):
        report = json.loads(manifest[key].read_text(encoding="utf-8"))
        timestamps = charts._validate_report(report, name=key)
        assert timestamps.tzinfo is not None
        assert report["provenance"]["evaluation_class"] == "full_certification"
        assert report["provenance"]["git"]["dirty"] is False


def test_readme_uses_compact_summary_while_detailed_charts_live_on_benchmark_page():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "benchmark-summary.svg" in readme
    for detailed in (
        "longmemeval-targets.svg",
        "locomo-targets.svg",
        "performance-targets.svg",
        "engine-comparison.svg",
        "recall-latency-pareto.svg",
    ):
        assert detailed not in readme
    benchmarks = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    for detailed in (
        "longmemeval-targets.svg",
        "locomo-targets.svg",
        "performance-targets.svg",
        "engine-comparison.svg",
        "recall-latency-pareto.svg",
    ):
        assert detailed in benchmarks
