"""Offline tests for BEIR/RULER/optional industry suite runners and load scripts."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from bench.eval import optional_suites
from bench.eval.datasets import RulerDataset, load_dataset
from bench.eval.run_beir import load_beir_directory, run_beir
from bench.ycsb_memory import WORKLOADS, choose_operation

pytestmark = pytest.mark.unit


def _beir_fixture(root: Path, *, header: bool = True) -> Path:
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    (root / "corpus.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "d1", "title": "Travel", "text": "Alice moved to Berlin."}),
                json.dumps({"_id": "d2", "title": "Food", "text": "Bob cooked pasta in Rome."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "queries.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"_id": "q1", "text": "Which city did Alice move to Berlin?"}),
                json.dumps({"_id": "q2", "text": "What pasta did Bob cook?"}),
                json.dumps({"_id": "q3", "text": "No qrel query?"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = []
    if header:
        rows.append("query-id\tcorpus-id\tscore")
    rows += ["q1\td1\t1", "q2\td2\t1"]
    (root / "qrels" / "test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def test_beir_local_runner_outputs_evalreport_metrics_and_provenance(tmp_path):
    root = _beir_fixture(tmp_path / "beir")
    corpus, queries, qrels, checksums = load_beir_directory(root)
    assert set(corpus) == {"d1", "d2"}
    assert "Berlin" in corpus["d1"]
    assert len(queries) == 3
    assert qrels == {"q1": ["d1"], "q2": ["d2"]}
    assert set(checksums) == {"corpus.jsonl", "queries.jsonl", "test.tsv"}

    prefix = tmp_path / "out" / "beir_report"
    payload = run_beir(
        root=root,
        engine_name="bm25_sparse",
        cutoffs=(1, 5),
        k=5,
        stats_samples=20,
        result_label="adapted",
        output_prefix=prefix,
    )
    overall = payload["overall"]
    assert payload["num_questions"] == 2
    assert overall["recall_at_1"] == pytest.approx(1.0)
    assert overall["recall_at_5"] == pytest.approx(1.0)
    assert overall["complete_evidence_coverage_at_1"] == pytest.approx(1.0)
    assert payload["provenance"]["dataset"]["name"] == "beir"
    assert payload["provenance"]["dataset"]["sha256"] == checksums["corpus.jsonl"]
    assert payload["provenance"]["config"]["fairness_track"] == "A_controlled_retrieval"
    assert payload["provenance"]["config"]["result_label"] == "adapted"
    json.dumps(payload, allow_nan=False)
    for suffix in (".json", ".md", ".csv"):
        assert prefix.with_suffix(suffix).is_file()
    assert (tmp_path / "out" / "beir_report.summary.csv").is_file()


def test_beir_headerless_qrels_and_missing_file_errors(tmp_path):
    root = _beir_fixture(tmp_path / "beir_headerless", header=False)
    _corpus, _queries, qrels, _checksums = load_beir_directory(root)
    assert qrels == {"q1": ["d1"], "q2": ["d2"]}
    (root / "queries.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        load_beir_directory(root)


def test_ruler_dataset_loader_and_factory(tmp_path):
    path = tmp_path / "ruler.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "row-1",
                "context": "Paragraph one.\n\nParagraph two with the answer 42.",
                "questions": ["What is the answer?", "Second question?"],
                "answers": [["42"], ["second"]],
                "metadata": {"task": "niah", "question_types": ["single_hop", "multi_hop"]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = load_dataset("ruler", str(path), chunk_chars=40)
    assert isinstance(dataset, RulerDataset)
    sample = next(dataset.load())
    assert sample.sample_id == "row-1"
    assert sample.sessions[0].session_id == "row-1:context"
    assert len(sample.sessions[0].messages) >= 1
    assert [question.category for question in sample.questions] == [
        "single_hop",
        "multi_hop",
    ]
    assert sample.questions[0].answer == "42"
    filtered = RulerDataset(path, source="missing-task")
    assert list(filtered.load()) == []
    with pytest.raises(ValueError):
        RulerDataset(path, chunk_chars=0)


def test_optional_suites_report_blocked_without_fabricating_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(optional_suites, "_module_available", lambda name: False)
    monkeypatch.setattr(optional_suites.shutil, "which", lambda name: None)

    assert optional_suites.suite_status("mteb")["available"] is False
    payload = optional_suites.run_suite("mteb", tmp_path / "mteb", parameters={})
    assert payload["status"] == "BLOCKED"
    assert payload["metrics"] == {}
    assert "not installed" in payload["reason"]
    assert (tmp_path / "mteb" / "mteb_status.json").is_file()
    status_json = json.loads((tmp_path / "mteb" / "mteb_status.json").read_text())
    assert status_json["status"] == "BLOCKED"
    assert status_json["metrics"] == {}
    assert (tmp_path / "mteb" / "mteb_status.md").is_file()

    swe = optional_suites.run_suite("swe_bench", tmp_path / "swe")
    assert swe["status"] == "BLOCKED"

    load = optional_suites.suite_status("loadtest")
    assert load["scripts"]["k6"]["exists"] is True
    assert load["scripts"]["locust"]["exists"] is True
    assert load["k6_binary"] is None and load["locust_module"] is False
    load_payload = optional_suites.run_suite("loadtest", tmp_path / "loadtest")
    assert load_payload["status"] == "BLOCKED"
    assert "Missing load tool" in load_payload["reason"]
    k6_script = Path("bench/loadtest/k6_retrieval.js").read_text()
    locust_script = Path("bench/loadtest/locustfile.py").read_text()
    assert "/v1/memories/recall" in k6_script
    assert "/v1/memories/recall" in locust_script
    assert "X-API-Key" in locust_script


def test_optional_succes_missing_parameters_are_blocked_without_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(optional_suites, "_module_available", lambda name: True)
    # swe_bench available but no predictions -> blocked, never fabricated.
    swe = optional_suites.run_suite("swe_bench", tmp_path / "swe", parameters={})
    assert swe["status"] == "BLOCKED"
    assert "predictions" in swe["reason"]
    # mteb available but no tasks -> blocked.
    mteb = optional_suites.run_suite("mteb", tmp_path / "mteb", parameters={})
    assert mteb["status"] == "BLOCKED"
    assert "tasks" in mteb["reason"]
    # vectordb_bench available but no command -> blocked.
    vdb = optional_suites.run_suite("vectordb_bench", tmp_path / "vdb", parameters={})
    assert vdb["status"] == "BLOCKED"
    assert "command" in vdb["reason"]


def test_ycsb_operation_mix_is_deterministic_and_known_workloads():
    assert set(WORKLOADS) >= {"A", "B", "C", "D", "E"}
    rng = random.Random(7)
    draws = [choose_operation(rng, "A") for _ in range(200)]
    assert {"read", "update"} == set(draws)
    rng_c = random.Random(0)
    assert all(choose_operation(rng_c, "C") == "read" for _ in range(20))
    with pytest.raises(KeyError):
        choose_operation(random.Random(0), "Z")


def test_beir_duplicate_ids_are_rejected(tmp_path):
    root = _beir_fixture(tmp_path / "beir_dupe")
    lines = (root / "corpus.jsonl").read_text().splitlines()
    lines.append(lines[0])
    (root / "corpus.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Duplicate BEIR corpus document id"):
        load_beir_directory(root)
