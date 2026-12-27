"""Offline tests for benchmark quality/regression gates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.eval.check_gates import evaluate_gate, main, run_gates
from bench.eval.datasets import EvalDataset, EvalMessage, EvalQuestion, EvalSample, EvalSession
from bench.eval.harness import EvalConfig, EvalHarness

pytestmark = pytest.mark.unit


class _Client:
    def __init__(self, *, wrong: bool = False) -> None:
        self.rows = []
        self.wrong = wrong
        self.count = 0

    def remember(self, text, user_id, session_id=None, type="fact"):
        self.count += 1
        memory = SimpleNamespace(id=f"m-{self.count}", text="wrong memory" if self.wrong else "Berlin")
        self.rows.append(memory)
        return memory

    def recall(self, query, user_id, k):
        if self.wrong:
            return []
        return [SimpleNamespace(memory=memory, score=1.0) for memory in self.rows[:k]]


class _Dataset(EvalDataset):
    name = "synthetic"

    def load(self):
        yield EvalSample(
            "s",
            [EvalSession("s1", [EvalMessage("alice", "I live in Berlin", "s1:0")])],
            [EvalQuestion("q", "Where?", "Berlin", "single_hop", ["s1:0"])],
        )


def _report(tmp_path: Path, *, wrong: bool = False, config: EvalConfig | None = None):
    dataset = _Dataset()
    cfg = config or EvalConfig(
        k=5,
        do_qa=False,
        cutoffs=(1, 5),
        stats_samples=10,
        result_label="synthetic",
        fairness_track="A_controlled_retrieval",
    )
    report = EvalHarness(_Client(wrong=wrong), engine_name="fake").run(dataset, cfg)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report.to_dict(), allow_nan=False), encoding="utf-8")
    return path, report.to_dict()


def test_gate_passes_and_detects_quality_or_provenance_regressions(tmp_path):
    path, report = _report(tmp_path)
    config = json.loads(Path("bench/eval/quality_gates.json").read_text())
    gate = config["gates"][0]
    result = evaluate_gate(report, gate, path=str(path))
    assert result["status"] == "PASS"
    assert result["passed"] is True
    assert result["metrics"]["recall_at_5"]["passed"] is True

    _bad_path, bad_report = _report(tmp_path, wrong=True)
    bad = evaluate_gate(bad_report, gate, path="bad")
    assert bad["status"] == "FAIL"
    assert any("recall_at_5" in failure for failure in bad["failures"])

    no_prov = dict(bad_report)
    no_prov["provenance"] = {}
    missing = evaluate_gate(no_prov, gate)
    assert missing["status"] == "FAIL"
    assert any("git commit" in failure for failure in missing["failures"])

    # Full-scope gate rejects subset reports rather than treating them as full.
    _subset_path, subset_report = _report(
        tmp_path,
        config=EvalConfig(
            k=5,
            do_qa=False,
            max_samples=1,
            cutoffs=(1, 5),
            stats_samples=10,
            result_label="adapted",
        ),
    )
    subset_report["dataset"] = "longmemeval"
    full_gate = config["gates"][1]
    subset_result = evaluate_gate(subset_report, full_gate)
    assert subset_result["status"] == "FAIL"
    assert any("full dataset" in failure for failure in subset_result["failures"])


def test_gate_missing_required_fails_and_optional_is_skipped(tmp_path):
    path, report = _report(tmp_path)
    config = json.loads(Path("bench/eval/quality_gates.json").read_text())
    results = run_gates([(path, report)], config)
    by_gate = {item["gate"]: item for item in results}
    assert by_gate["synthetic-smoke-quality"]["status"] == "PASS"
    assert by_gate["longmemeval-full-targets"]["status"] == "SKIPPED"
    assert by_gate["longmemeval-full-targets"]["passed"] is True  # skipped is non-failing

    # Selected required gate with no matching report fails.
    results = run_gates([], config, selected=["synthetic-smoke-quality"])
    assert results[0]["status"] == "FAIL"
    assert results[0]["passed"] is False


def test_gate_cli_writes_artifacts_and_exit_codes(tmp_path, capsys):
    path, _report_data = _report(tmp_path)
    out = tmp_path / "gates" / "result"
    code = main(
        [
            "--input",
            str(path),
            "--config",
            "bench/eval/quality_gates.json",
            "--gate",
            "synthetic-smoke-quality",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    assert out.with_suffix(".json").is_file()
    assert out.with_suffix(".md").is_file()
    payload = json.loads(out.with_suffix(".json").read_text())
    assert payload["passed"] is True
    assert "PASS" in out.with_suffix(".md").read_text()
    assert capsys.readouterr().out

    wrong_path, _wrong = _report(tmp_path, wrong=True)
    code = main(
        [
            "--input",
            str(wrong_path),
            "--config",
            "bench/eval/quality_gates.json",
            "--gate",
            "synthetic-smoke-quality",
        ]
    )
    assert code == 1


def test_gate_enforces_exact_identity_counts_and_dataset_checksum(tmp_path):
    _path, report = _report(tmp_path)
    gate = {
        "name": "exact",
        "dataset": "synthetic",
        "result_labels": ["synthetic"],
        "engine": "other-engine",
        "ingest_mode": "session",
        "dataset_sha256": "0" * 64,
        "min_samples": 2,
        "min_questions": 2,
        "required": True,
        "max_failed_queries": 0,
        "metrics": {"recall_at_5": {"min": 0.5}},
    }
    result = evaluate_gate(report, gate)
    assert result["status"] == "FAIL"
    failures = " ".join(result["failures"])
    assert "engine" in failures
    assert "ingest_mode" in failures
    assert "dataset sha256" in failures
    assert "num_samples" in failures
    assert "num_questions" in failures
