"""Offline tests for benchmark quality/regression gates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.eval.check_gates import evaluate_gate, main, run_gates
from bench.eval.datasets import EvalDataset, EvalMessage, EvalQuestion, EvalSample, EvalSession
from bench.eval.gate_status import classify_gate_status, write_gate_status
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


def _clone(value):
    return json.loads(json.dumps(value))


def _synthetic_gate():
    config = json.loads(Path("bench/eval/quality_gates.json").read_text())
    return _clone(config["gates"][0])


def test_gate_rejects_nonfinite_missing_results_and_invalid_commit(tmp_path):
    _path, report = _report(tmp_path)
    gate = _synthetic_gate()

    nan_report = _clone(report)
    nan_report["overall"]["recall_at_5"] = float("nan")
    result = evaluate_gate(nan_report, gate)
    assert result["status"] == "FAIL"
    assert any("non-finite" in failure for failure in result["failures"])

    inf_report = _clone(report)
    inf_report["overall"]["mrr"] = float("inf")
    result = evaluate_gate(inf_report, gate)
    assert result["status"] == "FAIL"
    assert any("non-finite" in failure for failure in result["failures"])

    missing_results = _clone(report)
    missing_results.pop("results")
    result = evaluate_gate(missing_results, gate)
    assert result["status"] == "FAIL"
    assert any("results" in failure for failure in result["failures"])

    truncated_results = _clone(report)
    truncated_results["results"] = []
    result = evaluate_gate(truncated_results, gate)
    assert result["status"] == "FAIL"
    assert any("results length" in failure for failure in result["failures"])

    bad_commit = _clone(report)
    bad_commit["provenance"]["git"]["commit"] = "not-a-sha"
    result = evaluate_gate(bad_commit, gate)
    assert result["status"] == "FAIL"
    assert any("invalid provenance git commit SHA" in failure for failure in result["failures"])

    short_commit = _clone(report)
    short_commit["provenance"]["git"]["commit"] = "abc123"
    result = evaluate_gate(short_commit, gate)
    assert result["status"] == "FAIL"
    assert any("invalid provenance git commit SHA" in failure for failure in result["failures"])


def test_gate_enforces_exact_counts_failure_accounting_and_ranking_protocol(tmp_path):
    _path, report = _report(tmp_path)
    gate = _synthetic_gate()
    gate["exact_samples"] = 2
    gate["exact_questions"] = 2
    result = evaluate_gate(report, gate)
    assert result["status"] == "FAIL"
    failures = " ".join(result["failures"])
    assert "num_samples 1 != required exact 2" in failures
    assert "num_questions 1 != required exact 2" in failures

    inconsistent_failures = _clone(report)
    inconsistent_failures["failures"].append(
        {"stage": "retrieve", "sample_id": "s", "question_id": "q", "error": "boom"}
    )
    result = evaluate_gate(inconsistent_failures, _synthetic_gate())
    assert result["status"] == "FAIL"
    failures = " ".join(result["failures"])
    assert "failed_queries" in failures
    assert "failures list" in failures

    wrong_provenance = _clone(report)
    wrong_provenance["provenance"]["failed_query_count"] = 2
    result = evaluate_gate(wrong_provenance, _synthetic_gate())
    assert result["status"] == "FAIL"
    assert any("provenance failed_query_count" in failure for failure in result["failures"])

    protocol_gate = _synthetic_gate()
    protocol_gate["require_ranking_protocol"] = True
    assert evaluate_gate(report, protocol_gate)["status"] == "PASS"
    missing_protocol = _clone(report)
    missing_protocol["provenance"].pop("ranking_protocol", None)
    missing_protocol["provenance"].pop("ranking_protocol_details", None)
    result = evaluate_gate(missing_protocol, protocol_gate)
    assert result["status"] == "FAIL"
    assert any("ranking_protocol" in failure for failure in result["failures"])

    dataset_mismatch = _clone(report)
    dataset_mismatch["provenance"]["dataset"]["name"] = "other"
    result = evaluate_gate(dataset_mismatch, _synthetic_gate())
    assert result["status"] == "FAIL"
    assert any("provenance dataset name" in failure for failure in result["failures"])


def test_gate_enforces_answer_model_when_qa_evaluated_and_actual_token_budgets(tmp_path):
    _path, report = _report(tmp_path)
    gate = _synthetic_gate()
    gate["require_answer_model"] = True
    gate["answer_model"] = "judge-model"
    qa_report = _clone(report)
    qa_report["qa_evaluated"] = 1
    qa_report["results"][0]["qa_correct"] = True
    qa_report["results"][0]["qa_score"] = 1.0
    qa_report["overall"]["qa_accuracy"] = 1.0
    result = evaluate_gate(qa_report, gate)
    assert result["status"] == "FAIL"
    assert any("answer model identity" in failure for failure in result["failures"])

    qa_report["provenance"]["answer_model"] = "judge-model"
    result = evaluate_gate(qa_report, gate)
    assert result["status"] == "PASS", result["failures"]
    assert result["answer_model"] == "judge-model"

    qa_report["provenance"]["answer_model"] = "different-model"
    result = evaluate_gate(qa_report, gate)
    assert result["status"] == "FAIL"
    assert any("answer_model identity does not match" in failure for failure in result["failures"])

    token_gate = _synthetic_gate()
    token_gate["require_token_budgets"] = True
    token_gate["token_budgets"] = [512, 1024, 2048, 4096, 8192]
    result = evaluate_gate(report, token_gate)
    assert result["status"] == "PASS", result["failures"]

    over_budget = _clone(report)
    coverage = over_budget["results"][0]["token_budget_coverage"]["512"]
    coverage["context_tokens_used"] = 9999
    result = evaluate_gate(over_budget, token_gate)
    assert result["status"] == "FAIL"
    assert any("9999 tokens > budget 512" in failure for failure in result["failures"])

    within_flag = _clone(report)
    within_flag["results"][0]["token_budget_coverage"]["512"][
        "context_tokens_within_budget"
    ] = False
    result = evaluate_gate(within_flag, token_gate)
    assert result["status"] == "FAIL"
    assert any("context_tokens_within_budget" in failure for failure in result["failures"])

    missing_budget = _clone(token_gate)
    missing_budget["token_budgets"] = [512, 999]
    result = evaluate_gate(report, missing_budget)
    assert result["status"] == "FAIL"
    assert any("missing required [999]" in failure for failure in result["failures"])

    actual_tokenizer_gate = _clone(token_gate)
    actual_tokenizer_gate["require_actual_tokenizer"] = True
    result = evaluate_gate(report, actual_tokenizer_gate)
    assert result["status"] == "FAIL"
    assert any("actual tokenizer" in failure for failure in result["failures"])


def test_gate_status_classification_and_artifacts(tmp_path):
    threshold_payload = {
        "passed": False,
        "results": [
            {"failures": ["recall_at_5=0.8 < min 0.95", "recall_at_20=0.98 < min 0.99"]}
        ],
    }
    assert classify_gate_status(1, threshold_payload)[0] == "threshold-not-met"
    quality_payload = {
        "passed": False,
        "results": [{"failures": ["artifact results missing or not a list"]}],
    }
    assert classify_gate_status(1, quality_payload)[0] == "failed-quality"
    assert classify_gate_status(0, {"passed": True, "results": []})[0] == "PASS"

    gate_json = tmp_path / "gate.json"
    gate_json.write_text(json.dumps(threshold_payload), encoding="utf-8")
    status_json = tmp_path / "gate_status.json"
    summary = tmp_path / "summary.md"
    payload = write_gate_status(
        gate_name="longmemeval-full-targets",
        exit_code=1,
        gate_json=gate_json,
        status_json=status_json,
        summary_path=summary,
    )
    assert payload["status"] == "threshold-not-met"
    assert payload["passed"] is False
    data = json.loads(status_json.read_text())
    assert data["threshold_not_met"] is True
    text = summary.read_text()
    assert "threshold-not-met" in text
    assert "longmemeval-full-targets" in text
