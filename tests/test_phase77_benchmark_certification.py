"""Phase 77 regressions: P99 metrics, engineering gates and honest blockers."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

from bench.eval.dashboard import build_dashboard, load_reports
from bench.eval.datasets import EvalDataset
from bench.eval.harness import EvalConfig, EvalHarness, QuestionResult
from bench.p99_from_raw import compute_p99_summary

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "docs/archive/benchmarks/phase62-70-certification"


def test_p99_latency_is_reported_in_overall_category_markdown_and_ci():
    class _Dataset(EvalDataset):
        name = "synthetic"

        def load(self):
            return iter(())

    result = QuestionResult(
        question_id="q1",
        category="multi_hop",
        recall_at_k=1.0,
        precision_at_k=0.2,
        mrr=1.0,
        ndcg_at_k=1.0,
        has_evidence=True,
        latency_ms=12.5,
        cutoff_metrics={"5": {"recall": 1.0, "complete_evidence": True}},
        complete_evidence_coverage_at_k=True,
        complete_session_coverage_at_k=True,
        session_recall_at_k=1.0,
    )
    config = EvalConfig(k=5, do_qa=False, cutoffs=(1, 5), stats_samples=10)
    report = EvalHarness._build_report(
        "synthetic",
        config,
        1,
        [result, result],
        1.0,
        provenance={"ranking_protocol": "shared_depth", "cutoffs": [1, 5]},
    )
    assert report.overall["latency_p99_ms"] == 12.5
    assert report.by_category["multi_hop"]["latency_p99_ms"] == 12.5
    assert "latency_p99_ms" in report.confidence_intervals["overall"]
    assert "P50/P95/P99" in report.to_markdown()
    # Dashboard row preserves P99 from report artifacts.
    payload = report.to_dict()
    tmp = Path("/tmp") / f"phase77-{id(report)}.json"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    rows, skipped = load_reports([tmp])
    tmp.unlink(missing_ok=True)
    assert rows and skipped == []
    assert rows[0]["latency_p99_ms"] == 12.5
    dashboard = build_dashboard(rows)
    assert dashboard["reports"][0]["latency_p99_ms"] == 12.5


def test_locomo_regression_and_engineering_target_gates_are_explicit():
    gates = json.loads((ROOT / "bench/eval/quality_gates.json").read_text())
    by_name = {gate["name"]: gate for gate in gates["gates"]}
    assert by_name["locomo-engineering-targets"]["metrics"] == {
        "recall_at_5": {"min": 0.85},
        "by_category.multi_hop.recall_at_5": {"min": 0.75},
        "latency_p95_ms": {"max": 50.0},
        "ingestion.records_per_sec": {"min": 250.0},
    }
    assert by_name["locomo-full-targets"]["metrics"]["ingestion.records_per_sec"] == {
        "min": 250.0
    }
    assert by_name["longmemeval-engineering-targets"]["metrics"] == {
        "recall_at_5": {"min": 0.97},
        "complete_session_coverage_at_5": {"min": 0.95},
        "complete_returned_evidence_coverage_at_5": {"min": 0.90},
        "latency_p95_ms": {"max": 100.0},
        "ingestion.records_per_sec": {"min": 200.0},
    }
    assert by_name["locomo-regression-complete-evidence"]["metrics"] == {
        "complete_evidence_coverage_at_5": {"min": 0.80},
        "complete_session_coverage_at_5": {"min": 0.85},
    }
    nightly = (ROOT / ".github/workflows/nightly-benchmarks.yml").read_text()
    assert "--gate locomo-engineering-targets" in nightly
    assert "gate_status" in nightly


def test_clean_artifacts_honestly_fail_proposed_targets_not_stamped_pass(tmp_path):
    raw = tmp_path / "locomo_raw.json"
    with gzip.open(CERT / "locomo_full_engine.raw.json.gz", "rb") as handle:
        raw.write_bytes(handle.read())
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "bench.eval.check_gates",
            "--input",
            str(raw),
            "--config",
            str(ROOT / "bench/eval/quality_gates.json"),
            "--gate",
            "locomo-engineering-targets",
            "--output",
            str(tmp_path / "gate"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1
    gate = json.loads((tmp_path / "gate.json").read_text())
    failures = gate["results"][0]["failures"]
    assert gate["passed"] is False
    assert any("recall_at_5" in item for item in failures)
    assert any("by_category.multi_hop.recall_at_5" in item for item in failures)
    assert any("latency_p95_ms" in item for item in failures)


def test_phase77_docs_separate_retrieval_only_from_blocked_qa():
    text = (ROOT / "docs/archive/engineering/PHASE77_BENCHMARKS.md").read_text()
    assert "retrieval-only" in text
    assert "BLOCKED" in text and "LongMemEval-M" in text and "MemoryAgentBench" in text
    assert "No QA score is fabricated" in text

def test_p99_supplemental_artifact_matches_clean_raw_and_metrics():
    committed = json.loads(
        (CERT / "p99_latency.json").read_text(encoding="utf-8")
    )
    computed = compute_p99_summary()
    assert computed == committed
    for name in ("longmemeval", "locomo", "beir_native"):
        report = computed["reports"][name]
        latency = report["latency_ms"]
        assert report["dirty"] is False
        assert report["report_commit"].startswith("6965dc8")
        assert report["matches_existing_p50"] is True
        assert report["matches_existing_p95"] is True
        assert latency["p50"] <= latency["p95"] <= latency["p99"]
        assert report["raw_artifact"].startswith("docs/archive/benchmarks/phase62-70-certification/")
