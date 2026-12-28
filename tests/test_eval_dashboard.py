"""Offline tests for the benchmark dashboard aggregator."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from bench.eval.dashboard import build_dashboard, load_reports, main, write_dashboard
from bench.eval.datasets import EvalDataset, EvalMessage, EvalQuestion, EvalSample, EvalSession
from bench.eval.harness import EvalConfig, EvalHarness

pytestmark = pytest.mark.unit


class _Result:
    def __init__(self, memory):
        self.memory = memory
        self.score = 1.0


class _Client:
    def __init__(self, name: str) -> None:
        self.engine_name = name
        self._rows = []
        self._count = 0

    def remember(self, text, user_id, session_id=None, type="fact"):
        self._count += 1
        memory = SimpleNamespace(id=f"m-{self._count}", text=text)
        self._rows.append(memory)
        return memory

    def recall(self, query, user_id, k):
        return [_Result(memory) for memory in self._rows[:k]]


class _FullDataset(EvalDataset):
    name = "longmemeval"

    def load(self):
        yield EvalSample(
            "q1",
            [EvalSession("s1", [EvalMessage("user", "I live in Berlin", "s1:0")])],
            [
                EvalQuestion(
                    "q1",
                    "Where do I live?",
                    "Berlin",
                    "single-session-user",
                    ["s1:0"],
                    evidence_sessions=["s1"],
                )
            ],
        )


def _make_report(tmp_path, engine_name, fairness_track, result_label, subset=False):
    config = EvalConfig(
        k=5,
        do_qa=False,
        max_samples=1 if subset else None,
        cutoffs=(1, 5, 20),
        stats_samples=10,
        result_label=result_label,
        fairness_track=fairness_track,
    )
    report = EvalHarness(_Client(engine_name), engine_name=engine_name).run(
        _FullDataset(), config
    )
    path = tmp_path / f"{engine_name}_{fairness_track}_{result_label}.json"
    path.write_text(json.dumps(report.to_dict(), allow_nan=False), encoding="utf-8")
    return path


def test_dashboard_separates_tracks_labels_and_evaluates_targets(tmp_path):
    path_a = _make_report(tmp_path, "engine-a", "B_native_memory_engine", "adapted")
    _make_report(tmp_path, "engine-b", "B_native_memory_engine", "adapted")
    _make_report(tmp_path, "dense", "A_controlled_retrieval", "adapted")
    _make_report(tmp_path, "engine-c", "B_native_memory_engine", "preliminary", subset=True)
    non_report = tmp_path / "other.json"
    non_report.write_text('{"not": "a report"}', encoding="utf-8")

    rows, skipped = load_reports([str(tmp_path)])
    assert len(rows) == 4
    assert len(skipped) == 1
    assert all(row["ranking_protocol"] == "shared_depth" for row in rows)
    assert all(row["ranking_requested_k"] == 20 for row in rows)
    assert all(row["ranking_cutoffs"] == [1, 5, 20] for row in rows)
    dashboard = build_dashboard(rows, skipped)
    assert len(dashboard["leaderboards"]) == 3
    joined = "\n".join(dashboard["leaderboards"])
    assert "A_controlled_retrieval" in joined
    assert "B_native_memory_engine" in joined
    assert "preliminary" in joined
    # Same track/label/adaptation share a board; different tracks/labels never merge.
    native_boards = [
        board for board in dashboard["leaderboards"].values()
        if board["fairness_track"] == "B_native_memory_engine"
        and board["result_label"] == "adapted"
    ]
    assert len(native_boards) == 1
    assert {entry["engine"] for entry in native_boards[0]["rows"]} == {"engine-a", "engine-b"}

    assert any(item["dataset"] == "longmemeval" for item in dashboard["reports"])
    target_statuses = {item["id"]: item["status"] for item in dashboard["targets"]}
    assert target_statuses["longmemeval_recall_at_5"] == "PASS"
    assert target_statuses["longmemeval_recall_at_20"] == "PASS"
    assert target_statuses["longmemeval_complete_session_at_5"] == "PASS"
    # Subset report is excluded from formal target attainment.
    assert all(
        item.get("result_label") != "preliminary"
        for item in dashboard["targets"]
        if item["id"] == "longmemeval_recall_at_5"
    )

    out = tmp_path / "dashboard"
    write_dashboard(dashboard, out)
    for name in ("dashboard.json", "dashboard.csv", "dashboard_categories.csv", "dashboard.md"):
        assert (out / name).is_file()
    reparsed = json.loads((out / "dashboard.json").read_text())
    assert len(reparsed["reports"]) == 4
    assert all(
        report["ranking_protocol"] == "shared_depth"
        and report["ranking_requested_k"] == 20
        for report in reparsed["reports"]
    )
    assert all(
        board["ranking_protocol"] == "shared_depth"
        for board in reparsed["leaderboards"].values()
    )
    with (out / "dashboard.csv").open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    assert all(row["fairness_track"] for row in csv_rows)
    assert all(row["ranking_protocol"] == "shared_depth" for row in csv_rows)
    assert all(row["ranking_requested_k"] == "20" for row in csv_rows)
    assert all(row["ranking_cutoffs"] == "1,5,20" for row in csv_rows)
    with (out / "dashboard_categories.csv").open() as handle:
        category_rows = list(csv.DictReader(handle))
    assert category_rows and category_rows[0]["category"] == "single-session-user"
    markdown = (out / "dashboard.md").read_text()
    assert "never merged across tracks/labels/adaptations" in markdown
    assert "B_native_memory_engine" in markdown
    assert "shared_depth" in markdown
    assert "requested_k=20" in markdown
    assert "Tracked targets not measured" in markdown
    assert path_a.name in markdown or str(path_a) in markdown

    # CLI end-to-end over directory input.
    cli_out = tmp_path / "cli-dashboard"
    assert main(["--input", str(tmp_path), "--output", str(cli_out)]) == 0
    assert (cli_out / "dashboard.json").is_file()


def test_dashboard_reports_unmeasured_targets_when_only_subsets_exist(tmp_path):
    path = _make_report(tmp_path, "engine-a", "B_native_memory_engine", "preliminary", subset=True)
    rows, skipped = load_reports([str(path)])
    dashboard = build_dashboard(rows, skipped)
    assert dashboard["targets"]
    assert all(item["status"] == "NOT_MEASURED" for item in dashboard["targets"])
    assert dashboard["unmeasured_targets"]
