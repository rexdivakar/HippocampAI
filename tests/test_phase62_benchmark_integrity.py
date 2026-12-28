"""Phase 62 benchmark integrity tests: provenance, gates, dashboard and workflows."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bench.eval import run_beir, run_eval
from bench.eval.check_gates import evaluate_gate, run_gates
from bench.eval.check_gates import main as gates_main
from bench.eval.dashboard import build_dashboard, load_reports, write_dashboard
from bench.eval.datasets import (
    EvalDataset,
    EvalMessage,
    EvalQuestion,
    EvalSample,
    EvalSession,
)
from bench.eval.gate_status import write_gate_status
from bench.eval.harness import EvalConfig, EvalHarness
from bench.eval.provenance import (
    EVALUATION_CLASSES,
    collect_provenance,
    compute_config_sha256,
    derive_evaluation_class,
)

pytestmark = pytest.mark.unit

LOCOMO_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
WORKFLOWS = Path(".github/workflows")


class _Client:
    engine_name = "hippocampai"

    def __init__(self) -> None:
        self.rows: list[Any] = []
        self.count = 0

    def remember(self, text: str, user_id: str, session_id=None, type="fact"):
        self.count += 1
        memory = SimpleNamespace(id=f"m-{self.count}", text=text)
        self.rows.append(memory)
        return memory

    def recall(self, query: str, user_id: str, k: int):
        return [SimpleNamespace(memory=memory, score=1.0) for memory in self.rows[:k]]


class _TinyLocomoDataset(EvalDataset):
    name = "locomo"
    source = "unit-test locomo"
    source_url = None
    license = "unit-test"
    license_url = None
    official_protocol = "unit-test"

    def load(self):
        yield EvalSample(
            "sample",
            [EvalSession("s1", [EvalMessage("alice", "I live in Berlin", "m1")])],
            [
                EvalQuestion(
                    "q1",
                    "Where?",
                    "Berlin",
                    "multi_hop",
                    ["m1"],
                    evidence_sessions=["s1"],
                )
            ],
        )


def _quality_gates() -> dict[str, Any]:
    return json.loads(Path("bench/eval/quality_gates.json").read_text(encoding="utf-8"))


def _gate(name: str) -> dict[str, Any]:
    for item in _quality_gates()["gates"]:
        if item["name"] == name:
            return copy.deepcopy(item)
    raise KeyError(name)


def _tiny_report(dataset_name: str = "locomo") -> dict[str, Any]:
    class _Dataset(_TinyLocomoDataset):
        name = dataset_name

    report = EvalHarness(_Client(), engine_name="hippocampai").run(
        _Dataset(),
        EvalConfig(
            k=5,
            do_qa=False,
            cutoffs=(1, 5, 20),
            stats_samples=10,
            result_label="adapted",
            fairness_track="B_native_memory_engine",
            ingest_mode="turn",
            evaluation_class="full_certification",
        ),
    )
    return report.to_dict()


def _full_locomo_report() -> dict[str, Any]:
    data = _tiny_report("locomo")
    data["dataset"] = "locomo"
    data["num_samples"] = 10
    data["num_questions"] = 1986
    data["num_questions_planned"] = 1986
    data["results"] = [{"question_id": f"q{index}"} for index in range(1986)]
    data["failures"] = []
    data["qa_evaluated"] = 0
    data["overall"] = {
        "recall_at_5": 0.8,
        "failed_samples": 0.0,
        "failed_queries": 0.0,
        "retrieval_scored_questions": 1986.0,
        "metric_scored_questions": 1986.0,
        "total_questions": 1986.0,
        "qa_accuracy": None,
        "qa_answerable_accuracy": None,
        "qa_abstention_accuracy": None,
        "qa_mean_score": None,
    }
    data["by_category"] = {
        "multi_hop": {
            "recall_at_5": 0.6,
            "count": 282.0,
            "retrieval_scored_questions": 282.0,
            "metric_scored_questions": 282.0,
            "total_questions": 282.0,
        },
        "single_hop": {
            "recall_at_5": 0.9,
            "count": 1704.0,
            "retrieval_scored_questions": 1704.0,
            "metric_scored_questions": 1704.0,
            "total_questions": 1704.0,
        },
    }
    provenance = data["provenance"]
    provenance["dataset"].update(
        {
            "name": "locomo",
            "sha256": LOCOMO_SHA,
            "version": None,
            "revision": provenance["comparison_lock"]["locomo"],
            "revision_source": "comparison_lock",
        }
    )
    provenance["sample_size"] = 10
    provenance["failed_query_count"] = 0
    provenance["failed_sample_count"] = 0
    provenance["engine"]["name"] = "hippocampai"
    return data


def _rehash(data: dict[str, Any]) -> None:
    provenance = data["provenance"]
    config = provenance["config"]
    provenance["config_sha256"] = compute_config_sha256(
        config,
        provenance.get("engine_settings") or {},
        provenance.get("environment") or {},
    )


def _set_evaluation_class(data: dict[str, Any], value: str) -> None:
    data["evaluation_class"] = value
    data["provenance"]["evaluation_class"] = value
    data["provenance"]["config"]["evaluation_class"] = value
    _rehash(data)


def test_config_sha256_is_normalized_stable_and_sensitive():
    config = {"b": 2, "a": {"z": 1, "y": (1, 2)}, "flag": True, "value": 5.0}
    settings = {"embed_model": "model-a", "top_k": 10}
    env = {"OMP_NUM_THREADS": "4", "CACHE_BACKEND": "local"}

    first = compute_config_sha256(config, settings, env)
    reordered = compute_config_sha256(
        {"a": {"y": [1, 2], "z": 1}, "value": 5, "flag": True, "b": 2},
        {"top_k": 10, "embed_model": "model-a"},
        {"CACHE_BACKEND": "local", "OMP_NUM_THREADS": "4"},
    )
    assert first == reordered
    assert len(first) == 64
    assert compute_config_sha256({"k": 10}, settings, env) != first
    assert compute_config_sha256(config, {"embed_model": "model-b"}, env) != first
    assert compute_config_sha256(config, settings, {"OMP_NUM_THREADS": "8"}) != first


def test_evaluation_class_derivation_and_explicit_override():
    assert derive_evaluation_class("synthetic", {"result_label": "synthetic"}) == (
        "synthetic_smoke_test"
    )
    assert derive_evaluation_class("longmemeval", {"result_label": "synthetic"}) == (
        "synthetic_smoke_test"
    )
    full = {"result_label": "adapted", "max_samples": None, "max_questions_per_sample": None}
    assert derive_evaluation_class("longmemeval", full) == "full_certification"
    assert derive_evaluation_class("locomo", {**full, "max_samples": 10}) == "smoke_test"
    assert derive_evaluation_class("locomo", {**full, "max_questions_per_sample": 2}) == (
        "smoke_test"
    )
    assert derive_evaluation_class("locomo", {**full, "result_label": "preliminary"}) == (
        "smoke_test"
    )
    assert derive_evaluation_class("locomo", {**full, "query_timeout_sec": 0.5}) == (
        "diagnostic_ablation"
    )
    assert derive_evaluation_class("locomo", {**full, "token_budgets": (512, 1024)}) == (
        "diagnostic_ablation"
    )
    assert derive_evaluation_class("locomo", {**full, "result_label": "ablation"}) == (
        "diagnostic_ablation"
    )
    assert derive_evaluation_class(
        "locomo", {**full, "evaluation_class": "diagnostic_ablation"}
    ) == "diagnostic_ablation"
    assert derive_evaluation_class(
        "locomo",
        {**full, "max_samples": 1},
        explicit="full_certification",
    ) == "full_certification"
    with pytest.raises(ValueError):
        derive_evaluation_class("locomo", full, explicit="not-a-class")
    assert set(EVALUATION_CLASSES) == {
        "synthetic_smoke_test",
        "smoke_test",
        "diagnostic_ablation",
        "full_certification",
    }


def test_provenance_emits_hashes_versions_models_and_dataset_revision(tmp_path):
    dataset_path = tmp_path / "locomo.json"
    dataset_path.write_text("[]", encoding="utf-8")
    dataset = SimpleNamespace(
        name="locomo",
        path=dataset_path,
        source="unit",
        source_url=None,
        license="unit",
        license_url=None,
        official_protocol=None,
    )
    engine = SimpleNamespace(
        engine_name="fake-engine",
        package_name="custom-pkg",
        package_version="1.2.3",
        config=SimpleNamespace(embed_model="fake-embed", top_k_final=5),
        engine_metadata={"label": "fake"},
    )
    provenance = collect_provenance(
        dataset=dataset,
        config=EvalConfig(result_label="adapted"),
        engine=engine,
        seed=3,
        sample_size=10,
    )
    lock = json.loads(Path("bench/comparison-lock.json").read_text(encoding="utf-8"))
    assert provenance["config_sha256"] == compute_config_sha256(
        provenance["config"],
        provenance["engine_settings"],
        provenance["environment"],
    )
    assert len(provenance["config_sha256"]) == 64
    assert provenance["evaluation_class"] == "full_certification"
    assert provenance["config"]["evaluation_class"] == "full_certification"
    assert provenance["dataset"]["revision"] == lock["locomo"]
    assert provenance["dataset"]["revision_source"] == "comparison_lock"
    assert provenance["models"]["embedding"]
    assert provenance["models"]["embedding_revision"] == lock["embedding"]
    assert provenance["dependencies"]
    assert provenance["git"]["commit"] is not None
    assert "dirty" in provenance["git"]
    assert provenance["hardware"]["platform"]
    assert provenance["engine"]["package"] == "custom-pkg"
    assert provenance["engine"]["package_version"] == "1.2.3"
    json.dumps(provenance, allow_nan=False)


def test_beir_provenance_has_dataset_version_revision_and_full_class(tmp_path):
    root = tmp_path / "scifact"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "text": "Alice moved to Berlin."}) + "\n",
        encoding="utf-8",
    )
    (root / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "Where did Alice move?"}) + "\n",
        encoding="utf-8",
    )
    (root / "qrels" / "test.tsv").write_text("q1\td1\t1\n", encoding="utf-8")
    payload = run_beir.run_beir(
        root=root,
        engine_name="bm25_sparse",
        cutoffs=(1, 5),
        k=5,
        stats_samples=10,
        result_label="adapted",
        output_prefix=tmp_path / "out" / "beir",
    )
    provenance = payload["provenance"]
    assert provenance["dataset"]["name"] == "beir"
    assert provenance["dataset"]["version"] == "scifact:test"
    assert len(provenance["dataset"]["revision"]) == 64
    assert provenance["dataset"]["revision_source"] == "beir_file_sha256_manifest"
    assert provenance["evaluation_class"] == "full_certification"
    assert provenance["config_sha256"] == compute_config_sha256(
        provenance["config"],
        provenance["engine_settings"],
        provenance["environment"],
    )
    for suffix in (".json", ".md", ".csv"):
        assert (tmp_path / "out" / f"beir{suffix}").is_file()
    markdown = (tmp_path / "out" / "beir.md").read_text(encoding="utf-8")
    assert "Evaluation class:** full_certification" in markdown
    assert "Config SHA-256:**" in markdown


def test_report_markdown_emits_evaluation_class_and_hashes():
    data = _tiny_report("synthetic")
    assert data["evaluation_class"] == "full_certification"  # explicit wins
    report = EvalHarness(_Client(), engine_name="hippocampai").run(
        _TinyLocomoDataset(),
        EvalConfig(
            k=5,
            do_qa=False,
            cutoffs=(1, 5),
            stats_samples=5,
            result_label="adapted",
            fairness_track="B_native_memory_engine",
        ),
    )
    assert report.evaluation_class == "full_certification"
    markdown = report.to_markdown()
    assert "Evaluation class:** full_certification" in markdown
    assert "Config SHA-256:**" in markdown
    assert "Dataset version / revision:**" in markdown
    assert "Embedding model / revision:**" in markdown


def test_locomo_full_gate_passes_and_fails_on_nested_multi_hop_metric(capsys):
    gate = _gate("locomo-full-targets")
    report = _full_locomo_report()
    result = evaluate_gate(report, gate)
    assert result["status"] == "PASS", result["failures"]
    assert result["metrics"]["recall_at_5"]["passed"] is True
    assert result["metrics"]["by_category.multi_hop.recall_at_5"]["passed"] is True
    assert result["evaluation_class"] == "full_certification"

    low_overall = copy.deepcopy(report)
    low_overall["overall"]["recall_at_5"] = 0.7
    failed = evaluate_gate(low_overall, gate)
    assert failed["status"] == "FAIL"
    assert any(
        "recall_at_5=0.7 < min 0.75" in failure for failure in failed["failures"]
    )

    low_multi = copy.deepcopy(report)
    low_multi["by_category"]["multi_hop"]["recall_at_5"] = 0.4
    failed = evaluate_gate(low_multi, gate)
    assert failed["status"] == "FAIL"
    assert any(
        "by_category.multi_hop.recall_at_5=0.4 < min 0.5" in failure
        for failure in failed["failures"]
    )
    assert failed["metrics"]["by_category.multi_hop.recall_at_5"]["passed"] is False

    missing_category = copy.deepcopy(report)
    missing_category["by_category"].pop("multi_hop")
    failed = evaluate_gate(missing_category, gate)
    assert failed["status"] == "FAIL"
    assert any(
        "by_category.multi_hop.recall_at_5 missing" in failure
        for failure in failed["failures"]
    )


def test_full_gate_rejects_smoke_diagnostic_and_missing_evaluation_class():
    gate = _gate("locomo-full-targets")
    base = _full_locomo_report()
    for cls in ("smoke_test", "diagnostic_ablation", "synthetic_smoke_test"):
        report = copy.deepcopy(base)
        _set_evaluation_class(report, cls)
        result = evaluate_gate(report, gate)
        assert result["status"] == "FAIL"
        assert any(
            "evaluation_class" in failure and "full_certification" in failure
            for failure in result["failures"]
        )

    missing = copy.deepcopy(base)
    missing.pop("evaluation_class", None)
    missing["provenance"].pop("evaluation_class", None)
    missing["provenance"]["config"].pop("evaluation_class", None)
    _rehash(missing)
    result = evaluate_gate(missing, gate)
    assert result["status"] == "FAIL"
    assert any("missing provenance evaluation_class" in failure for failure in result["failures"])

    blocked = copy.deepcopy(base)
    blocked["status"] = "BLOCKED"
    blocked["provenance"]["status"] = "BLOCKED"
    result = evaluate_gate(blocked, gate)
    assert result["status"] == "FAIL"
    assert any("blocked" in failure for failure in result["failures"])

    subset = copy.deepcopy(base)
    subset["provenance"]["config"]["max_samples"] = 2
    subset["provenance"]["config"]["result_label"] = "preliminary"
    subset["provenance"]["config"]["evaluation_class"] = "smoke_test"
    subset["evaluation_class"] = "smoke_test"
    subset["provenance"]["evaluation_class"] = "smoke_test"
    _rehash(subset)
    result = evaluate_gate(subset, gate)
    assert result["status"] == "FAIL"
    assert any("full dataset" in failure for failure in result["failures"])


def test_gate_rejects_nan_inf_zero_denominators_and_inconsistent_counts():
    gate = _gate("synthetic-smoke-quality")
    report = _tiny_report("synthetic")
    report["provenance"]["dataset"]["name"] = "synthetic"
    report["dataset"] = "synthetic"
    report["provenance"]["config"]["result_label"] = "synthetic"
    report["provenance"]["config"]["evaluation_class"] = "synthetic_smoke_test"
    report["evaluation_class"] = "synthetic_smoke_test"
    report["provenance"]["evaluation_class"] = "synthetic_smoke_test"
    # Degrade to synthetic label with recomputed hash to isolate denominator checks.
    _rehash(report)
    assert evaluate_gate(report, gate)["status"] == "PASS"

    for field, value, expected in (
        ("overall_nan", float("nan"), "non-finite"),
        ("overall_inf", float("inf"), "non-finite"),
    ):
        bad = copy.deepcopy(report)
        if field == "overall_nan":
            bad["overall"]["recall_at_5"] = value
        else:
            bad["overall"]["mrr"] = value
        result = evaluate_gate(bad, gate)
        assert result["status"] == "FAIL"
        assert any(expected in failure for failure in result["failures"])
        json.dumps(result, allow_nan=False)

    zero_samples = copy.deepcopy(report)
    zero_samples["num_samples"] = 0
    zero_samples["provenance"]["sample_size"] = 0
    result = evaluate_gate(zero_samples, gate)
    assert result["status"] == "FAIL"
    assert any("num_samples" in failure for failure in result["failures"])

    zero_questions = copy.deepcopy(report)
    zero_questions["num_questions"] = 0
    result = evaluate_gate(zero_questions, gate)
    assert result["status"] == "FAIL"
    assert any("num_questions" in failure for failure in result["failures"])

    empty_results = copy.deepcopy(report)
    empty_results["results"] = []
    result = evaluate_gate(empty_results, gate)
    assert result["status"] == "FAIL"
    assert any("results length" in failure for failure in result["failures"])
    assert any("results list is empty" in failure for failure in result["failures"])

    zero_scored = copy.deepcopy(report)
    zero_scored["overall"]["retrieval_scored_questions"] = 0.0
    zero_scored["overall"]["metric_scored_questions"] = 0.0
    result = evaluate_gate(zero_scored, gate)
    assert result["status"] == "FAIL"
    assert any("scored_questions denominator" in failure for failure in result["failures"])

    missing_scored = copy.deepcopy(report)
    missing_scored["overall"].pop("retrieval_scored_questions", None)
    missing_scored["overall"].pop("metric_scored_questions", None)
    result = evaluate_gate(missing_scored, gate)
    assert result["status"] == "FAIL"
    assert any("missing scored_questions denominator" in failure for failure in result["failures"])

    missing_results = copy.deepcopy(report)
    missing_results.pop("results")
    result = evaluate_gate(missing_results, gate)
    assert result["status"] == "FAIL"
    assert any("results" in failure for failure in result["failures"])

    bad_failure_count = copy.deepcopy(report)
    bad_failure_count["overall"]["failed_queries"] = 1.0
    result = evaluate_gate(bad_failure_count, gate)
    assert result["status"] == "FAIL"
    assert any("failed_queries" in failure for failure in result["failures"]) 

    bad_qa_count = copy.deepcopy(report)
    bad_qa_count["qa_evaluated"] = 1
    bad_qa_count["overall"]["qa_accuracy"] = 1.0
    result = evaluate_gate(bad_qa_count, gate)
    assert result["status"] == "FAIL"
    assert any("qa_evaluated" in failure for failure in result["failures"])


def test_gate_rejects_metadata_mismatches_and_requires_hashes_versions_models():
    base = _full_locomo_report()
    gate = _gate("locomo-full-targets")

    missing_config_hash = copy.deepcopy(base)
    missing_config_hash["provenance"].pop("config_sha256", None)
    result = evaluate_gate(missing_config_hash, gate)
    assert result["status"] == "FAIL"
    assert any("config_sha256" in failure for failure in result["failures"])

    mismatch_config_hash = copy.deepcopy(base)
    mismatch_config_hash["provenance"]["config"]["seed"] = 999
    result = evaluate_gate(mismatch_config_hash, gate)
    assert result["status"] == "FAIL"
    assert any("config_sha256 mismatch" in failure for failure in result["failures"])

    expected_config_hash = copy.deepcopy(gate)
    expected_config_hash["config_sha256"] = "0" * 64
    result = evaluate_gate(base, expected_config_hash)
    assert result["status"] == "FAIL"
    assert any("config_sha256" in failure and "required" in failure for failure in result["failures"])

    missing_dataset_version = copy.deepcopy(base)
    missing_dataset_version["provenance"]["dataset"]["version"] = None
    missing_dataset_version["provenance"]["dataset"]["revision"] = None
    result = evaluate_gate(missing_dataset_version, gate)
    assert result["status"] == "FAIL"
    assert any("dataset version/revision" in failure for failure in result["failures"])

    mismatched_dataset_version = copy.deepcopy(gate)
    mismatched_dataset_version["dataset_version"] = "locomo-v1"
    result = evaluate_gate(base, mismatched_dataset_version)
    assert result["status"] == "FAIL"
    assert any("dataset version" in failure for failure in result["failures"])

    missing_dependencies = copy.deepcopy(base)
    missing_dependencies["provenance"]["dependencies"] = {"numpy": None}
    result = evaluate_gate(missing_dependencies, gate)
    assert result["status"] == "FAIL"
    assert any("dependency versions" in failure or "dependencies" in failure for failure in result["failures"])

    expected_dependencies = copy.deepcopy(gate)
    expected_dependencies["dependency_versions"] = {"numpy": "0.0.0-not-real"}
    result = evaluate_gate(base, expected_dependencies)
    assert result["status"] == "FAIL"
    assert any("dependency numpy version" in failure for failure in result["failures"])

    missing_model_revision = copy.deepcopy(base)
    missing_model_revision["provenance"]["models"]["embedding_revision"] = None
    result = evaluate_gate(missing_model_revision, gate)
    assert result["status"] == "FAIL"
    assert any("model revision" in failure for failure in result["failures"])

    expected_model = copy.deepcopy(gate)
    expected_model["embedding_model"] = "different-model"
    result = evaluate_gate(base, expected_model)
    assert result["status"] == "FAIL"
    assert any("embedding model" in failure for failure in result["failures"])

    missing_hardware = copy.deepcopy(base)
    missing_hardware["provenance"]["hardware"] = {}
    result = evaluate_gate(missing_hardware, gate)
    assert result["status"] == "FAIL"
    assert any("hardware metadata" in failure for failure in result["failures"])

    mismatched_hardware = copy.deepcopy(gate)
    mismatched_hardware["hardware"] = {"system": "NotTheSystem"}
    result = evaluate_gate(base, mismatched_hardware)
    assert result["status"] == "FAIL"
    assert any("hardware metadata system" in failure for failure in result["failures"])


def test_gate_supports_ci_statistics_and_statistical_thresholds():
    report = _tiny_report("locomo")
    report["dataset"] = "locomo"
    report["provenance"]["dataset"].update(
        {
            "name": "locomo",
            "sha256": LOCOMO_SHA,
            "revision": "rev-1",
            "version": "v1",
        }
    )
    report["provenance"]["config"]["result_label"] = "adapted"
    _rehash(report)
    gate = {
        "name": "statistical",
        "dataset": "locomo",
        "allowed_evaluation_classes": ["full_certification"],
        "metrics": {
            "recall_at_5": {
                "min": 0.5,
                "require_ci": True,
                "min_n": 1,
                "max_ci_width": 0.5,
            }
        },
    }
    result = evaluate_gate(report, gate)
    assert result["status"] == "PASS", result["failures"]
    assert result["metrics"]["recall_at_5"]["n"] == 1

    low_n = copy.deepcopy(gate)
    low_n["metrics"]["recall_at_5"]["min_n"] = 999
    result = evaluate_gate(report, low_n)
    assert result["status"] == "FAIL"
    assert any("confidence interval n" in failure for failure in result["failures"])

    missing_ci = copy.deepcopy(report)
    missing_ci["confidence_intervals"] = {}
    result = evaluate_gate(missing_ci, gate)
    assert result["status"] == "FAIL"
    assert any("confidence interval missing" in failure for failure in result["failures"])

    min_scored_gate = {
        "name": "min_scored",
        "dataset": "locomo",
        "min_scored_questions": 2,
        "allowed_evaluation_classes": ["full_certification"],
        "metrics": {"recall_at_5": {"min": 0.1}},
    }
    result = evaluate_gate(report, min_scored_gate)
    assert result["status"] == "FAIL"
    assert any("scored_questions 1 < required 2" in failure for failure in result["failures"])


def test_dashboard_separates_evaluation_class_and_targets_only_full_certification(tmp_path):
    full = _full_locomo_report()
    diagnostic = copy.deepcopy(full)
    _set_evaluation_class(diagnostic, "diagnostic_ablation")
    smoke = copy.deepcopy(full)
    _set_evaluation_class(smoke, "smoke_test")

    paths = []
    for name, payload in (("full", full), ("diagnostic", diagnostic), ("smoke", smoke)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    rows, skipped = load_reports([str(tmp_path)])
    assert len(rows) == 3
    assert skipped == []
    dashboard = build_dashboard(rows, skipped)
    assert len(dashboard["leaderboards"]) == 3
    classes = {board["evaluation_class"] for board in dashboard["leaderboards"].values()}
    assert classes == {"full_certification", "diagnostic_ablation", "smoke_test"}
    out = tmp_path / "dashboard"
    write_dashboard(dashboard, out)
    with (out / "dashboard.csv").open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert {row["evaluation_class"] for row in csv_rows} == classes
    markdown = (out / "dashboard.md").read_text(encoding="utf-8")
    assert "diagnostic_ablation" in markdown
    assert "smoke_test" in markdown
    assert "never merged across tracks/labels/adaptations" in markdown

    only_diagnostic_dir = tmp_path / "diag_only"
    only_diagnostic_dir.mkdir()
    (only_diagnostic_dir / "diag.json").write_text(json.dumps(diagnostic), encoding="utf-8")
    rows, _ = load_reports([str(only_diagnostic_dir)])
    dash = build_dashboard(rows)
    # LongMemEval targets must not be measured by LoCoMo diagnostics; diagnostic
    # classes are also excluded from target eligibility in general.
    assert all(item["status"] != "PASS" for item in dash["targets"])

    # A LongMemEval-labelled diagnostic artifact must not satisfy formal targets.
    rows, _ = load_reports([str(tmp_path / "diag_only" / "diag.json")])
    dash_diag = build_dashboard(
        [
            {
                **row,
                "dataset": "longmemeval",
                "evaluation_class": "diagnostic_ablation",
                "is_subset": False,
                "result_label": "adapted",
            }
            for row in rows
        ]
    )
    assert all(item["status"] == "NOT_MEASURED" for item in dash_diag["targets"])

    # Dashboard CLI can select by evaluation class and keeps classes separated.
    cli_diag = tmp_path / "cli_diag"
    from bench.eval.dashboard import main as dashboard_main

    assert (
        dashboard_main(
            [
                "--input",
                str(tmp_path / "full.json"),
                str(tmp_path / "diagnostic.json"),
                str(tmp_path / "smoke.json"),
                "--output",
                str(cli_diag),
                "--evaluation-class",
                "diagnostic_ablation",
            ]
        )
        == 0
    )
    cli_payload = json.loads((cli_diag / "dashboard.json").read_text(encoding="utf-8"))
    assert len(cli_payload["reports"]) == 1
    assert cli_payload["reports"][0]["evaluation_class"] == "diagnostic_ablation"


def test_failed_gate_exit_nonzero_and_status_artifacts(tmp_path, capsys):
    report = _full_locomo_report()
    report["overall"]["recall_at_5"] = 0.5
    report["by_category"]["multi_hop"]["recall_at_5"] = 0.1
    report_path = tmp_path / "locomo.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "gates" / "locomo_gate"
    code = gates_main(
        [
            "--input",
            str(report_path),
            "--config",
            "bench/eval/quality_gates.json",
            "--gate",
            "locomo-full-targets",
            "--output",
            str(out),
        ]
    )
    assert code == 1
    payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["status"] == "FAIL"
    assert payload["passed"] is False
    assert payload["results"][0]["gate"] == "locomo-full-targets"
    assert out.with_suffix(".md").is_file()
    assert "FAIL" in out.with_suffix(".md").read_text(encoding="utf-8")
    assert capsys.readouterr().out

    status_json = tmp_path / "gate_status.json"
    summary = tmp_path / "summary.md"
    status = write_gate_status(
        gate_name="locomo-full-targets",
        exit_code=code,
        gate_json=out.with_suffix(".json"),
        gate_md=out.with_suffix(".md"),
        status_json=status_json,
        summary_path=summary,
    )
    assert status["passed"] is False
    assert status["threshold_not_met"] is True
    assert "locomo-full-targets" in summary.read_text(encoding="utf-8")
    assert json.loads(status_json.read_text(encoding="utf-8"))["status"] == "threshold-not-met"


def test_gate_cli_rejects_nonfinite_json_without_emitting_invalid_json(tmp_path, capsys):
    report = _tiny_report("synthetic")
    report["dataset"] = "synthetic"
    report["provenance"]["dataset"]["name"] = "synthetic"
    report["provenance"]["config"]["result_label"] = "synthetic"
    report["provenance"]["config"]["evaluation_class"] = "synthetic_smoke_test"
    report["evaluation_class"] = "synthetic_smoke_test"
    report["provenance"]["evaluation_class"] = "synthetic_smoke_test"
    _rehash(report)
    report["overall"]["recall_at_5"] = float("nan")
    report_path = tmp_path / "nan_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "nan_gate"
    code = gates_main(
        [
            "--input",
            str(report_path),
            "--config",
            "bench/eval/quality_gates.json",
            "--gate",
            "synthetic-smoke-quality",
            "--output",
            str(out),
        ]
    )
    assert code == 1
    rendered = out.with_suffix(".json").read_text(encoding="utf-8")
    parsed = json.loads(rendered)
    assert "NaN" not in rendered
    assert parsed["passed"] is False
    assert any("non-finite" in failure for failure in parsed["results"][0]["failures"])
    assert capsys.readouterr().out


def test_selected_gate_missing_report_fails():
    results = run_gates([], _quality_gates(), selected=["locomo-full-targets"])
    assert results[0]["status"] == "FAIL"
    assert results[0]["passed"] is False


def test_cli_publishes_reports_even_on_query_failures_and_timeouts(tmp_path, monkeypatch):
    class _FlakyClient(_Client):
        def __init__(self) -> None:
            super().__init__()
            self._recall_calls = 0

        def recall(self, query: str, user_id: str, k: int):
            self._recall_calls += 1
            if self._recall_calls == 1:
                raise RuntimeError("backend unavailable")
            if "dog" in query.lower():
                import time

                time.sleep(0.2)
            return super().recall(query, user_id, k)

    monkeypatch.setattr(run_eval, "_build_engine", lambda name: _FlakyClient())
    prefix = tmp_path / "failed_run" / "report"
    code = run_eval.main(
        [
            "--dataset",
            "synthetic",
            "--engine",
            "hippocampai",
            "--no-qa",
            "--cutoffs",
            "1,5",
            "--stats-samples",
            "10",
            "--query-timeout",
            "0.01",
            "--output",
            str(prefix),
        ]
    )
    assert code == 0
    json_path = prefix.with_suffix(".json")
    assert json_path.is_file()
    assert prefix.with_suffix(".md").is_file()
    assert prefix.with_suffix(".csv").is_file()
    assert (tmp_path / "failed_run" / "report.summary.csv").is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["evaluation_class"] == "synthetic_smoke_test"
    assert payload["overall"]["failed_queries"] >= 1
    assert payload["failures"]
    raw_gate = copy.deepcopy(payload)
    result = evaluate_gate(raw_gate, _gate("synthetic-smoke-quality"))
    assert result["status"] == "FAIL"

    # Gate artifact writing via CLI nonzero exit leaves readable JSON/MD.
    out = tmp_path / "failed_run" / "gate"
    gate_code = gates_main(
        [
            "--input",
            str(json_path),
            "--config",
            "bench/eval/quality_gates.json",
            "--gate",
            "synthetic-smoke-quality",
            "--output",
            str(out),
        ]
    )
    assert gate_code == 1
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["passed"] is False


def test_cli_publishes_failure_artifact_when_harness_run_raises(tmp_path, monkeypatch):
    def _explode(self, dataset, config):
        raise RuntimeError("fatal harness failure")

    monkeypatch.setattr(run_eval, "_build_engine", lambda name: _Client())
    monkeypatch.setattr(run_eval.EvalHarness, "run", _explode)
    prefix = tmp_path / "crash" / "report"
    code = run_eval.main(
        [
            "--dataset",
            "synthetic",
            "--engine",
            "hippocampai",
            "--no-qa",
            "--output",
            str(prefix),
        ]
    )
    assert code == 1
    json_path = prefix.with_suffix(".json")
    assert json_path.is_file()
    assert prefix.with_suffix(".md").is_file()
    assert prefix.with_suffix(".csv").is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["status"] == "FAILED"
    assert payload["failures"][0]["stage"] == "run"
    assert evaluate_gate(payload, _gate("synthetic-smoke-quality"))["status"] == "FAIL"


def test_run_beir_cli_publishes_failure_artifact_on_exception(tmp_path, capsys):
    prefix = tmp_path / "beir_crash" / "report"
    code = run_beir.main(
        [
            "--path",
            str(tmp_path / "missing_beir"),
            "--engine",
            "bm25_sparse",
            "--output",
            str(prefix),
        ]
    )
    assert code == 1
    json_path = prefix.with_suffix(".json")
    assert json_path.is_file()
    assert prefix.with_suffix(".md").is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["provenance"]["status"] == "FAILED"
    assert payload["failures"][0]["stage"] == "run"
    assert "BEIR evaluation failed" in capsys.readouterr().err


def test_run_beir_publishes_artifacts_even_when_all_queries_fail(tmp_path, monkeypatch):
    root = tmp_path / "broken_beir"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "text": "doc one"}) + "\n", encoding="utf-8"
    )
    (root / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "query one"}) + "\n", encoding="utf-8"
    )
    (root / "qrels" / "test.tsv").write_text("q1\td1\t1\n", encoding="utf-8")

    class _BrokenEngine:
        def remember(self, **kwargs):
            raise RuntimeError("ingest failure")

        def recall(self, **kwargs):
            raise RuntimeError("retrieval failure")

    monkeypatch.setattr(run_beir, "build_engine", lambda name: _BrokenEngine())
    prefix = tmp_path / "out" / "broken"
    payload = run_beir.run_beir(
        root=root,
        engine_name="bm25_sparse",
        cutoffs=(1, 5),
        k=5,
        stats_samples=10,
        result_label="adapted",
        output_prefix=prefix,
    )
    assert payload["failures"]
    assert payload["overall"]["retrieval_failed_questions"] == 1.0
    for suffix in (".json", ".md", ".csv"):
        assert prefix.with_suffix(suffix).is_file()
    assert (tmp_path / "out" / "broken.summary.csv").is_file()
    assert json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))["failures"]


def _load_workflow(name: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:  # pragma: no cover - PyYAML is present in dev env
        pytest.skip("PyYAML not installed")
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_benchmark_workflows_have_no_suppressed_failures_and_all_gates():
    for name in (
        "nightly-benchmarks.yml",
        "benchmark-gates.yml",
        "memory-comparison.yml",
        "large-scale.yml",
    ):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert "continue-on-error: true" not in text
        assert "continue-on-error:true" not in text.replace(" ", "")
        for pattern in ("|| true", "|| echo", "|| exit 0", "|| :"):
            assert pattern not in text

    nightly = _load_workflow("nightly-benchmarks.yml")
    jobs = nightly["jobs"]
    assert set(jobs) == {"longmemeval", "locomo", "beir-scifact"}

    expected_gates = {
        "longmemeval": {"longmemeval-full-targets"},
        "locomo": {"locomo-full-targets"},
        "beir-scifact": {
            "beir-scifact-bm25",
            "beir-scifact-hippocampai-full",
        },
    }
    for job_name, job in jobs.items():
        steps = job.get("steps") or []
        gate_steps = [
            step
            for step in steps
            if isinstance(step, dict) and "bench.eval.check_gates" in str(step.get("run") or "")
        ]
        assert gate_steps, f"{job_name} has no quality gate step"
        seen_gates: set[str] = set()
        for step in gate_steps:
            run = str(step.get("run") or "")
            assert step.get("if") == "always()", f"{job_name} gate must run always"
            assert "bench.eval.gate_status" in run
            assert 'exit "$rc"' in run
            assert "--status-json" in run
            assert "--summary-path" in run
            assert "continue-on-error" not in step
            for gate_name in expected_gates[job_name]:
                if f"--gate {gate_name}" in run:
                    seen_gates.add(gate_name)
        assert seen_gates == expected_gates[job_name]

        dashboard_steps = [
            step
            for step in steps
            if isinstance(step, dict) and "bench.eval.dashboard" in str(step.get("run") or "")
        ]
        assert dashboard_steps, f"{job_name} has no dashboard render step"
        for step in dashboard_steps:
            assert step.get("if") == "always()"
            run = str(step.get("run") or "")
            assert "if [ -s" in run or "if [ ${#inputs[@]} -gt 0 ]" in run
            assert "|| true" not in run and "|| echo" not in run

        upload_steps = [
            step
            for step in steps
            if isinstance(step, dict)
            and str(step.get("uses") or "").startswith("actions/upload-artifact@")
        ]
        assert upload_steps, f"{job_name} has no upload artifact step"
        for step in upload_steps:
            assert step.get("if") == "always()"
            with_block = step.get("with") or {}
            assert "reports/" in str(with_block.get("path") or "") or "benchmark-gate/" in str(with_block.get("path") or "")
            assert with_block.get("if-no-files-found") == "error"

    gates = _load_workflow("benchmark-gates.yml")
    pr_job = gates["jobs"]["quality-gate"]
    pr_steps = pr_job["steps"]
    pr_gate_steps = [
        step
        for step in pr_steps
        if isinstance(step, dict) and "bench.eval.check_gates" in str(step.get("run") or "")
    ]
    assert len(pr_gate_steps) == 2
    for step in pr_gate_steps:
        run = str(step.get("run") or "")
        assert step.get("if") == "always()"
        assert 'exit "$rc"' in run
        assert "bench.eval.gate_status" in run
    pr_dashboard = [
        step
        for step in pr_steps
        if isinstance(step, dict) and "bench.eval.dashboard" in str(step.get("run") or "")
    ]
    assert pr_dashboard and pr_dashboard[0].get("if") == "always()"
    pr_upload = [
        step
        for step in pr_steps
        if isinstance(step, dict)
        and str(step.get("uses") or "").startswith("actions/upload-artifact@")
    ]
    assert pr_upload and pr_upload[-1].get("if") == "always()"

    config_gate_names = {gate["name"] for gate in _quality_gates()["gates"]}
    for names in expected_gates.values():
        assert names <= config_gate_names


def test_actionlint_if_installed():
    actionlint = shutil.which("actionlint")
    if not actionlint:
        pytest.skip("actionlint not installed")
    proc = subprocess.run(
        [actionlint, *sorted(str(path) for path in WORKFLOWS.glob("*.yml"))],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
