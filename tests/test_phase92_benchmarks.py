"""Benchmark publication provenance, uncertainty, honesty and stale-check tests."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import generate_readme_charts as charts  # noqa: E402

from bench.eval.stats import latency_summary  # noqa: E402

pytestmark = pytest.mark.unit


def _report(path: Path | str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _resolved() -> dict:
    return charts.load_manifest(ROOT, ROOT / "bench/benchmark_manifest.json")


def test_manifest_primary_artifacts_have_clean_provenance_and_cis():
    resolved = _resolved()
    manifest = resolved["manifest"]
    assert manifest["benchmark_set"] == "hippocampai-public-benchmarks"
    assert manifest["schema_version"] == 2
    assert [c["id"] for c in manifest["categories"]] == ["A", "B", "C", "D", "E"]
    assert "bench/benchmark_manifest.json" not in json.dumps(manifest["artifacts"])
    commits = set()
    expected_engine_versions = {"native": "0.6.1", "control": "1.0"}
    for group, engine_kind, mapping in (
        ("native", "native", resolved["native"]),
        ("controls", "control", resolved["controls"]),
    ):
        for bench, path in mapping.items():
            report = _report(path)
            provenance = report["provenance"]
            assert provenance["evaluation_class"] == "full_certification"
            assert provenance["git"]["dirty"] is False
            assert provenance["engine"]["package_version"] == expected_engine_versions[engine_kind]
            commits.add(provenance["git"]["commit"])
            assert provenance["command"]
            assert provenance["dataset"]["sha256"] or provenance["dataset"]["revision"]
            assert report["ingestion"]["failed_samples"] == 0
            assert provenance["failed_query_count"] == 0
            assert provenance["config"]["token_budgets"] == [512, 1024, 2048, 4096, 8192]
            assert provenance["config"]["do_qa"] is False
            overall_ci = report["confidence_intervals"]["overall"]
            for metric in ("recall_at_5", "latency_p95_ms"):
                assert report["overall"][metric] is not None
                ci = overall_ci[metric]
                assert ci["confidence"] == 0.95
                assert ci["samples"] >= 50
                assert ci["n"] > 0
                assert ci["low"] <= ci["mean"] + 1e-12
                assert ci["mean"] <= ci["high"] + 1e-12
                assert math.isclose(
                    ci["mean"], report["overall"][metric], rel_tol=1e-9, abs_tol=1e-9
                )
    assert commits == {manifest["provenance"]["primary"]["expected_commit"]}


def test_additional_beir_and_memoryagentbench_artifacts_are_honest():
    resolved = _resolved()
    native_sci = _report(resolved["native"]["beir_scifact"])
    native_nfc = _report(resolved["native"]["beir_nfcorpus"])
    for report in (native_sci, native_nfc):
        assert report["provenance"]["evaluation_class"] == "full_certification"
        assert report["provenance"]["git"]["dirty"] is False
        assert report["provenance"]["dataset"]["metadata"]["file_sha256"]["corpus.jsonl"]
        assert report["overall"]["recall_at_5"] is not None
        assert report["provenance"]["failed_query_count"] == 0
        assert report["ingestion"]["failed_samples"] == 0
    chart_sources = _report(ROOT / "docs/assets/charts/manifest.json")["sources"]
    assert chart_sources["native"]["beir_nfcorpus"].endswith("beir_nfcorpus_hippocampai_metrics.json")
    assert chart_sources["controls"]["beir_nfcorpus"].endswith("beir_nfcorpus_bm25_metrics.json")

    diagnostics = resolved["diagnostics"]
    assert set(diagnostics) == {
        "memoryagentbench_hippocampai",
        "memoryagentbench_bm25",
    }
    for key, path in diagnostics.items():
        report = _report(path)
        provenance = report["provenance"]
        assert provenance["evaluation_class"] == "diagnostic_ablation"
        assert provenance["git"]["dirty"] is False
        # No per-chunk gold labels upstream: retrieval evidence metrics are unevaluated.
        assert report["overall"].get("recall_at_5") is None
        assert report["overall"].get("complete_evidence_coverage_at_5") is None
        assert report["overall"]["latency_p95_ms"] is not None
        assert report["overall"]["mean_context_tokens"] > 0
        assert report["qa_evaluated"] == 0
        assert provenance["failed_query_count"] == 0
    blocked = _report(ROOT / "bench/benchmark_manifest.json")["blocked_comparisons"]
    blocked_text = json.dumps(blocked).lower()
    assert "official qa" in blocked_text or "answer/judge" in blocked_text
    assert "longmemeval-m" in blocked_text
    assert "competitor" in blocked_text
    assert "memoryagentbench" in blocked_text
    assert "1m and 10m" in blocked_text
    assert "sparse" in blocked_text
    competitors = _report(ROOT / "bench/benchmark_manifest.json")["competitor_status"]
    assert {row["name"] for row in competitors} == {
        "Mem0",
        "Zep",
        "Graphiti",
        "Letta",
        "MemOS",
        "Cognee",
        "Supermemory",
    }
    assert all(row["status"] == "BLOCKED" and row["available"] is False for row in competitors)


def test_p99_latency_matches_raw_artifacts_and_variability_is_consistent():
    resolved = _resolved()
    p99 = _report(resolved["supporting"]["p99_latency"])
    reports = p99["reports"]
    expected_runs = {
        "longmemeval_full_engine",
        "longmemeval_full_engine_r2",
        "locomo_full_engine",
        "locomo_full_engine_r2",
        "beir_scifact_hippocampai",
        "beir_scifact_bm25",
        "beir_nfcorpus_hippocampai",
        "beir_nfcorpus_bm25",
        "mab_conflict_resolution_hippocampai",
        "mab_conflict_resolution_bm25",
    }
    assert expected_runs <= set(reports)
    for run, entry in reports.items():
        raw_path = ROOT / entry["raw_artifact"]
        metrics_path = ROOT / entry["metrics_artifact"]
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == entry["raw_sha256"]
        assert hashlib.sha256(metrics_path.read_bytes()).hexdigest() == entry["metrics_sha256"]
        assert entry["dirty"] is False
        raw = json.loads(gzip.open(raw_path, "rt", encoding="utf-8").read())
        assert raw["provenance"]["git"]["commit"] == entry["report_commit"]
        latencies = [
            float(item["latency_ms"])
            for item in raw["results"]
            if item.get("latency_ms") is not None and not item.get("retrieval_failed")
        ]
        summary = latency_summary(latencies)
        for key, metric in (
            ("p50", "latency_p50_ms"),
            ("p95", "latency_p95_ms"),
            ("p99", "latency_p99_ms"),
        ):
            expected = summary[key]
            measured = entry["latency_ms"][key]
            assert measured is not None
            assert math.isclose(
                float(expected), float(measured), rel_tol=1e-4, abs_tol=1e-4
            )
            if raw["overall"].get(metric) is not None:
                assert math.isclose(
                    float(expected), float(raw["overall"][metric]), rel_tol=1e-4, abs_tol=1e-4
                )

    variability = _report(resolved["supporting"]["variability"])
    assert variability["schema_version"] == 1
    assert variability["commit"] == _report(resolved["native"]["longmemeval"])["provenance"]["git"]["commit"]
    assert set(variability["repeats"]) == {"longmemeval", "locomo"}
    for benchmark, payload in variability["repeats"].items():
        assert (ROOT / payload["run_1_artifact"]).is_file()
        assert (ROOT / payload["run_2_artifact"]).is_file()
        metrics = payload["metrics"]
        for metric in (
            "recall_at_5",
            "complete_evidence_coverage_at_5",
            "latency_p95_ms",
            "records_per_sec",
        ):
            assert metric in metrics
        for metric, row in metrics.items():
            assert row["delta"] == pytest.approx(row["run_2"] - row["run_1"])
            assert row["range"] == pytest.approx(abs(row["delta"]))
            assert row["mean"] == pytest.approx((row["run_1"] + row["run_2"]) / 2)
            assert row["stdev"] == pytest.approx(abs(row["delta"]) / math.sqrt(2))


def test_commands_and_dataset_lock_are_reproducible_without_secrets_or_abs_paths():
    resolved = _resolved()
    commands = _report(ROOT / "docs/benchmarks/full-dataset-eval/commands.json")
    assert commands["measured_commit"] == _report(resolved["native"]["longmemeval"])[
        "provenance"
    ]["git"]["commit"]
    assert "longmemeval_full_engine" in commands["runs"]
    assert "beir_nfcorpus_hippocampai" in commands["runs"]
    assert "mab_conflict_resolution_hippocampai" in commands["runs"]
    for name, run in commands["runs"].items():
        assert run["command"], name
        assert run["git_dirty"] is False
        assert run["dataset"]["revision"] or run["dataset"]["sha256"], name
    serialized = json.dumps(commands)
    assert "/private/" not in serialized
    assert "/Users/" not in serialized
    assert "sk-" not in serialized
    lock = json.loads((ROOT / "bench/comparison-lock.json").read_text(encoding="utf-8"))
    assert lock["locomo"] == "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
    assert lock["longmemeval"] == "98d7416c24c778c2fee6e6f3006e7a073259d48f"
    assert lock["embedding"] == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert lock["beir_scifact"].startswith("sha256:")
    assert lock["beir_nfcorpus"].startswith("sha256:")
    assert "MemoryAgentBench@" in lock["memoryagentbench"]
    for value in lock.values():
        assert "/Users/" not in value and "/private/" not in value


def test_generated_charts_tables_and_stale_metric_check(tmp_path, monkeypatch):
    manifest_path = ROOT / "bench/benchmark_manifest.json"
    out1 = tmp_path / "charts1"
    out2 = tmp_path / "charts2"
    tables: dict[str, str] = {}
    meta1 = charts.generate(ROOT, manifest_path, out1, tables_out=tables)
    meta2 = charts.generate(ROOT, manifest_path, out2)
    assert meta1 == meta2
    assert {
        "highlights",
        "retrieval_quality",
        "latency",
        "ingestion",
        "evidence",
        "pareto",
        "scalability",
        "evolution",
        "competitor",
        "diagnostics",
        "standalone",
        "gates",
        "variability",
        "blocked",
        "provenance",
    } <= set(tables)
    assert "NFCorpus" in tables["retrieval_quality"]
    assert "95%" in tables["provenance"] or "CIs" in tables["provenance"]
    assert "FAIL" in tables["gates"] and "PASS" in tables["gates"]
    assert "longmemeval" in tables["variability"] and "locomo" in tables["variability"]
    assert "BLOCKED" in tables["blocked"]
    assert "Mem0" in tables["competitor"] and "Supermemory" in tables["competitor"]
    manifest = _report(out1 / "manifest.json")
    assert manifest["schema_version"] == 2
    assert manifest["sources"]["native"]["longmemeval"]
    assert manifest["sources"]["diagnostics"]["memoryagentbench_hippocampai"]
    assert manifest["sources"]["supporting"]["p99_latency"] == (
        "docs/benchmarks/full-dataset-eval/p99_latency.json"
    )
    assert manifest["sources"]["supporting"]["variability"] == (
        "docs/benchmarks/full-dataset-eval/variability.json"
    )
    assert manifest["sources"]["load_scale"]["tier_1000"] == (
        "docs/benchmarks/load-scale/tier_1000.json"
    )
    assert manifest["tables"] == meta1["tables"]
    assert manifest["competitor_chart_emitted"] is False

    # Synchronize/update docs in an isolated copy of the two marker-bearing docs,
    # then check that --check reports them as current.
    docs_root = tmp_path / "repo"
    (docs_root / "docs").mkdir(parents=True)
    (docs_root / "README.md").write_text(
        (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (docs_root / "docs/benchmarks.md").write_text(
        (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    stale = charts._update_doc_tables(docs_root, tables, write=True)
    assert isinstance(stale, list)
    problems = charts._check_generated(ROOT, manifest_path, ROOT / "docs/assets/charts")
    assert problems == []

    # Corrupt a primary metric in-memory: stale check must detect charts/tables drift.
    original_load = charts._load_json

    def corrupt(path):
        data = original_load(path)
        if Path(path).name == "longmemeval_full_engine_metrics.json":
            data = json.loads(json.dumps(data))
            data["overall"]["recall_at_5"] = 0.01
        return data

    monkeypatch.setattr(charts, "_load_json", corrupt)
    problems = charts._check_generated(ROOT, manifest_path, ROOT / "docs/assets/charts")
    assert problems
    assert any("stale" in problem.lower() for problem in problems)


def test_chart_generator_cli_check_succeeds():
    proc = subprocess.run(
        [sys.executable, "-m", "bench.generate_readme_charts", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "up to date" in proc.stdout


def test_readme_and_docs_keep_retrieval_vs_qa_separation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docs = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    for marker in (
        "<!-- BENCHMARK_HIGHLIGHTS_TABLE_START -->",
        "<!-- BENCHMARK_HIGHLIGHTS_TABLE_END -->",
    ):
        assert marker in readme
    for marker in (
        "<!-- BENCHMARK_RETRIEVAL_QUALITY_TABLE_START -->",
        "<!-- BENCHMARK_GATES_TABLE_START -->",
        "<!-- BENCHMARK_VARIABILITY_TABLE_START -->",
        "<!-- BENCHMARK_BLOCKED_TABLE_START -->",
    ):
        assert marker in docs
    assert "Full-dataset retrieval evaluation" in readme
    assert "Full-dataset retrieval evaluation" in docs
    assert "retrieval-only" in readme.lower()
    assert "BLOCKED" in docs and "95%" in docs
    assert "end-to-end answer accuracy" in docs.lower()
    assert "Phase 92" not in readme and "Phase 92" not in docs
    assert "full_certification" not in readme and "full_certification" not in docs
