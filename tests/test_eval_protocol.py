"""Protocol, provenance, fairness-label and failure-accounting tests for bench.eval."""

from __future__ import annotations

import csv
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

from bench.eval import run_eval
from bench.eval.datasets import (
    EvalDataset,
    EvalMessage,
    EvalQuestion,
    EvalSample,
    EvalSession,
    LocomoDataset,
    LongMemEvalDataset,
)
from bench.eval.harness import (
    EvalConfig,
    EvalHarness,
    _call_with_timeout,
    configure_timeout_executor,
    shutdown_timeout_executor,
    timeout_executor_stats,
)
from bench.eval.judge import (
    LLMJudge,
    longmemeval_judge_prompt,
    normalize_answer,
    score_locomo_answer,
)
from bench.eval.metrics import (
    average_precision_at_k,
    complete_evidence_coverage,
    hit_at_k,
)
from bench.eval.provenance import collect_provenance
from bench.eval.stats import latency_summary, percentile

pytestmark = pytest.mark.unit


class _Memory:
    def __init__(self, memory_id: str, text: str, session_id: str | None = None) -> None:
        self.id = memory_id
        self.text = text
        self.session_id = session_id


class _Result:
    def __init__(self, memory: _Memory, score: float = 1.0) -> None:
        self.memory = memory
        self.score = score


class _FakeClient:
    engine_name = "fake-engine"

    def __init__(self, order_by_query: dict[str, list[int]] | None = None) -> None:
        self.rows: dict[str, list[_Memory]] = {}
        self.order_by_query = order_by_query or {}
        self.queries: list[str] = []

    def remember(
        self, text: str, user_id: str, session_id: str | None = None, type: str = "fact"
    ) -> _Memory:
        rows = self.rows.setdefault(user_id, [])
        memory = _Memory(str(len(rows)), text, session_id)
        rows.append(memory)
        return memory

    def recall(self, query: str, user_id: str, k: int) -> list[_Result]:
        self.queries.append(query)
        rows = self.rows.get(user_id, [])
        if query in self.order_by_query:
            ordered = [rows[i] for i in self.order_by_query[query] if i < len(rows)]
        else:
            ordered = rows
        return [_Result(memory, 1.0) for memory in ordered[:k]]


class _Dataset(EvalDataset):
    name = "synthetic_custom"
    source = "unit-test fixture"
    source_url = None
    license = "internal test fixture"
    license_url = None
    official_protocol = None

    def __init__(self, sample: EvalSample) -> None:
        self.sample = sample

    def load(self):
        yield self.sample


def _session_samples() -> EvalSample:
    return EvalSample(
        sample_id="sample",
        sessions=[
            EvalSession(
                "s1",
                [
                    EvalMessage("alice", "Alice lives in Berlin", "m1"),
                    EvalMessage("alice", "Alice is allergic to peanuts", "m2"),
                ],
            ),
            EvalSession("s2", [EvalMessage("alice", "Alice adopted Pixel the dog", "m3")]),
        ],
        questions=[
            EvalQuestion(
                "q1", "query one", "Berlin", "single_hop", ["m1", "m2"], evidence_sessions=["s1"]
            ),
            EvalQuestion(
                "q2",
                "query two",
                "peanuts and Pixel",
                "multi_hop",
                ["m2", "m3"],
                evidence_sessions=["s1", "s2"],
            ),
        ],
    )


def test_multi_cutoff_session_coverage_and_provenance():
    # Ingestion order m1=0, m2=1, m3=2.
    client = _FakeClient({"query one": [0, 1, 2], "query two": [1, 2, 0]})
    dataset = _Dataset(_session_samples())
    report = EvalHarness(client, engine_name="fake-engine").run(
        dataset,
        EvalConfig(
            k=2,
            do_qa=False,
            cutoffs=(1, 2),
            stats_samples=25,
            result_label="preliminary",
            fairness_track="A_controlled_retrieval",
        ),
    )
    overall = report.overall
    # q1: recall@1=0.5, complete evidence@2=1, session covered at 1.
    # q2: session recall@1=0.5 and complete session@1=0; @2 both sessions covered.
    assert overall["recall_at_1"] == pytest.approx(0.5)
    assert overall["recall_at_2"] == pytest.approx(1.0)
    assert overall["complete_evidence_coverage_at_1"] == pytest.approx(0.0)
    assert overall["complete_evidence_coverage_at_2"] == pytest.approx(1.0)
    assert overall["session_recall_at_1"] == pytest.approx(0.75)
    assert overall["session_recall_at_2"] == pytest.approx(1.0)
    assert overall["complete_session_coverage_at_1"] == pytest.approx(0.5)
    assert overall["complete_session_coverage_at_2"] == pytest.approx(1.0)
    assert overall["retrieval_scored_questions"] == 2.0
    assert overall["qa_accuracy"] is None
    assert overall["mean_context_tokens"] > 0
    assert overall["latency_p50_ms"] is not None

    q1 = next(r for r in report.results if r.question_id == "q1")
    assert q1.cutoff_metrics["1"]["recall"] == pytest.approx(0.5)
    assert q1.cutoff_metrics["2"]["complete_evidence"] == 1.0
    assert q1.cutoff_metrics["1"]["session_recall"] == 1.0

    assert report.cuts == [1, 2]
    assert report.provenance["schema_version"] == 2
    assert report.provenance["engine"]["name"] == "fake-engine"
    assert report.provenance["dataset"]["license"] == "internal test fixture"
    assert report.provenance["seed"] == 0
    assert report.provenance["failed_query_count"] == 0
    assert report.provenance["sample_size"] == 1
    assert "locomo" in report.provenance["comparison_lock"]
    assert report.confidence_intervals["overall"]["recall_at_2"]["low"] <= 1.0
    assert "A_controlled_retrieval" in report.to_markdown()
    json.dumps(report.to_dict(), allow_nan=False)


def test_retrieval_failures_and_timeouts_are_accounted_not_scored_zero():
    sample = EvalSample(
        "sample",
        [EvalSession("s1", [EvalMessage("alice", "fact", "m1")])],
        [
            EvalQuestion("ok", "ok-query", "fact", "single_hop", ["m1"], evidence_sessions=["s1"]),
            EvalQuestion(
                "boom", "fail-query", "fact", "single_hop", ["m1"], evidence_sessions=["s1"]
            ),
            EvalQuestion(
                "slow", "slow-query", "fact", "single_hop", ["m1"], evidence_sessions=["s1"]
            ),
        ],
    )

    class FlakyClient(_FakeClient):
        def recall(self, query: str, user_id: str, k: int) -> list[_Result]:
            if query == "fail-query":
                raise RuntimeError("backend unavailable")
            if query == "slow-query":
                import time

                time.sleep(0.2)
                return super().recall(query, user_id, k)
            return super().recall(query, user_id, k)

    report = EvalHarness(FlakyClient(), engine_name="flaky").run(
        _Dataset(sample),
        EvalConfig(
            k=5,
            do_qa=False,
            cutoffs=(1, 5),
            stats_samples=10,
            query_timeout_sec=0.05,
        ),
    )
    assert report.overall["retrieval_scored_questions"] == 1.0
    assert report.overall["retrieval_failed_questions"] == 2.0
    assert report.overall["failed_queries"] == 2.0
    assert report.overall["recall_at_5"] == pytest.approx(1.0)
    assert len([f for f in report.failures if f["stage"] == "retrieve"]) == 2
    errors = {r.question_id: r.error for r in report.results if r.retrieval_failed}
    assert "backend unavailable" in (errors["boom"] or "")
    assert "timeout" in (errors["slow"] or "")
    assert report.provenance["failed_query_count"] == 2
    assert "Failures" in report.to_markdown()
    json.dumps(report.to_dict(), allow_nan=False)


def test_deduplicated_memory_still_covers_all_source_evidence_and_sessions():
    class DedupeClient(_FakeClient):
        def remember(self, text, user_id, session_id=None, type="fact"):
            rows = self.rows.setdefault(user_id, [])
            for row in rows:
                if row.text == text:
                    return row
            memory = _Memory("merged", text, session_id)
            rows.append(memory)
            return memory

    sample = EvalSample(
        "dedupe",
        [
            EvalSession("s1", [EvalMessage("a", "same text", "a1")]),
            EvalSession("s2", [EvalMessage("b", "same text", "b1")]),
        ],
        [
            EvalQuestion(
                "q",
                "query",
                "same",
                "multi_hop",
                ["a1", "b1"],
                evidence_sessions=["s1", "s2"],
            )
        ],
    )
    report = EvalHarness(DedupeClient(), engine_name="dedupe").run(
        _Dataset(sample), EvalConfig(k=1, do_qa=False, cutoffs=(1,), stats_samples=5)
    )
    result = report.results[0]
    # One merged memory represents both source turns and both sessions.
    assert result.cutoff_metrics["1"]["recall"] == pytest.approx(1.0)
    assert result.cutoff_metrics["1"]["complete_evidence"] == 1.0
    assert result.cutoff_metrics["1"]["session_recall"] == pytest.approx(1.0)
    assert result.cutoff_metrics["1"]["complete_session"] == 1.0


def test_longmemeval_abstention_and_answerable_are_scored_separately(tmp_path):
    path = tmp_path / "lme.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "question": "Where does Alice live?",
                    "answer": "Berlin",
                    "question_type": "single-session-user",
                    "question_date": "2025-05-02",
                    "haystack_session_ids": ["s1"],
                    "haystack_dates": ["2025-05-01"],
                    "answer_session_ids": ["s1"],
                    "haystack_sessions": [
                        [
                            {"role": "user", "content": "I live in Berlin", "has_answer": True},
                            {"role": "user", "content": "unrelated"},
                        ]
                    ],
                },
                {
                    "question_id": "q2_abs",
                    "question": "What is my hamster's name?",
                    "answer": "You did not mention this information.",
                    "question_type": "multi-session",
                    "question_date": "2025-05-02",
                    "haystack_session_ids": ["s2"],
                    "haystack_dates": ["2025-05-01"],
                    "answer_session_ids": ["s2"],
                    "haystack_sessions": [
                        [
                            {"role": "user", "content": "I have a cat Luna", "has_answer": True},
                        ]
                    ],
                },
            ]
        )
    )
    samples = list(LongMemEvalDataset(path).load())
    assert samples[0].questions[0].category == "single-session-user"
    assert samples[0].questions[0].evidence == ["s1:0"]
    assert samples[0].questions[0].evidence_sessions == ["s1"]
    abs_question = samples[1].questions[0]
    assert abs_question.abstention is True
    assert abs_question.category == "multi-session"
    assert abs_question.evidence == []
    assert abs_question.evidence_sessions == []

    class LongMemJudge:
        def answer_and_grade_longmemeval(
            self, category, question, gold, context, *, abstention=False, question_date=None
        ):
            return ("unanswerable" if abstention else "Berlin"), True

        def answer_and_grade(self, question, gold, context):
            return "answer", True

    dataset = _Dataset(
        EvalSample(
            "combined",
            samples[0].sessions
            + [
                EvalSession(
                    "s2-holder",
                    [
                        EvalMessage(
                            "user", "I have a cat Luna", "lme-abs-store"
                        )
                    ],
                )
            ],
            samples[0].questions + samples[1].questions,
        )
    )
    report = EvalHarness(
        _FakeClient(), judge=LongMemJudge(), engine_name="fake"  # type: ignore[arg-type]
    ).run(dataset, EvalConfig(k=5, do_qa=True, cutoffs=(1, 5), stats_samples=10))
    # Dataset name differs from longmemeval here, so verify generic path still records
    # abstention separately; the official routing path is covered below.
    assert report.overall["qa_abstention_accuracy"] == pytest.approx(1.0)
    assert report.overall["retrieval_scored_questions"] == 1.0

    class NamedLongMemDataset(_Dataset):
        name = "longmemeval"

    # Ensure the named LongMemEval protocol calls the task-aware judge method.
    class StrictJudge:
        def __init__(self) -> None:
            self.calls = []

        def answer_and_grade_longmemeval(
            self, category, question, gold, context, *, abstention=False, question_date=None
        ):
            self.calls.append((category, abstention, question_date))
            return ("NO ANSWER" if abstention else "Berlin"), True

    judge = StrictJudge()
    report2 = EvalHarness(
        _FakeClient(), judge=judge, engine_name="fake"  # type: ignore[arg-type]
    ).run(
        NamedLongMemDataset(
            EvalSample(
                "lme",
                samples[0].sessions + samples[1].sessions,
                samples[0].questions + samples[1].questions,
            )
        ),
        EvalConfig(k=5, do_qa=True, cutoffs=(1, 5), stats_samples=10),
    )
    assert report2.overall["qa_accuracy"] == pytest.approx(1.0)
    assert report2.overall["qa_answerable_accuracy"] == pytest.approx(1.0)
    assert report2.overall["qa_abstention_accuracy"] == pytest.approx(1.0)
    assert report2.overall["qa_task_averaged_accuracy"] == pytest.approx(1.0)
    assert report2.overall["retrieval_scored_questions"] == 1.0
    assert ("multi-session", True, "2025-05-02") in judge.calls
    assert "abstention" not in report2.by_category


def test_locomo_loader_categories_evidence_sessions_and_official_scores(tmp_path):
    path = tmp_path / "locomo.json"
    path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "conv",
                    "conversation": {
                        "session_1_date_time": "2023-05-01",
                        "session_1": [
                            {
                                "speaker": "Caroline",
                                "dia_id": "D1:1",
                                "text": "I went to the support group.",
                            }
                        ],
                        "session_2": [
                            {"speaker": "Melanie", "dia_id": "D2:1", "text": "I painted."}
                        ],
                    },
                    "qa": [
                        {
                            "question": "What did Caroline research?",
                            "answer": "Adoption agencies",
                            "evidence": ["D1:1"],
                            "category": 4,
                        },
                        {
                            "question": "Who is the prime minister?",
                            "adversarial_answer": "No information available",
                            "evidence": [],
                            "category": 5,
                        },
                    ],
                }
            ]
        )
    )
    sample = next(LocomoDataset(path).load())
    first, second = sample.questions
    assert first.category == "single_hop"
    assert first.evidence == ["D1:1"]
    assert first.evidence_sessions == ["session_1"]
    assert second.category == "adversarial"
    assert second.answer == "No information available"

    assert normalize_answer("The Cat, and Dog!") == "cat dog"
    assert score_locomo_answer("Adoption agencies", "adoption agencies", 4) == pytest.approx(1.0)
    assert score_locomo_answer("counseling", "Psychology; counseling", 3) == 0.0
    assert score_locomo_answer("psychology", "Psychology; counseling", 3) == pytest.approx(1.0)
    assert score_locomo_answer("alpha, beta", "alpha, gamma", 1) == pytest.approx(0.5)
    assert score_locomo_answer("No information available", "anything", 5) == 1.0
    assert score_locomo_answer("Paris", "anything", 5) == 0.0


def test_locomo_judge_method_uses_official_scorer_and_abstention_prompt():
    prompts = []

    class Provider:
        def generate(self, **kwargs):
            prompts.append(kwargs)
            return "No information available"

    judge = LLMJudge(Provider())
    predicted, score = judge.answer_and_score_locomo(
        "Who is the prime minister?", "No information available", "context", category=5
    )
    assert predicted == "No information available"
    assert score == 1.0
    assert "No information available" in prompts[0]["system"]

    temporal = longmemeval_judge_prompt("temporal-reasoning", "q", "a", "r")
    assert "off-by-one" in temporal
    abstention = longmemeval_judge_prompt(
        "multi-session", "q", "explanation", "r", abstention=True
    )
    assert "unanswerable" in abstention


def test_collect_provenance_checksum_engine_license_and_lock(tmp_path):
    dataset_path = tmp_path / "data.json"
    dataset_path.write_text("[{}]", encoding="utf-8")
    dataset = SimpleNamespace(
        name="custom",
        path=dataset_path,
        source="test-source",
        source_url="https://example.invalid",
        license="MIT",
        license_url=None,
        official_protocol="unit",
    )
    engine = SimpleNamespace(engine_name="custom-engine", package_name="custom-pkg")
    provenance = collect_provenance(
        dataset=dataset,
        config=EvalConfig(seed=7, cutoffs=(1, 5)),
        engine=engine,
        seed=7,
        sample_size=2,
        failed_query_count=1,
        failed_sample_count=0,
    )
    expected_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    assert provenance["dataset"]["sha256"] == expected_sha
    assert provenance["dataset"]["license"] == "MIT"
    assert provenance["engine"]["name"] == "custom-engine"
    assert provenance["engine"]["package"] == "custom-pkg"
    assert provenance["seed"] == 7
    assert provenance["failed_query_count"] == 1
    assert provenance["sample_size"] == 2
    assert "longmemeval" in provenance["comparison_lock"]
    assert provenance["timestamp"]


def test_cli_writes_json_markdown_and_csv_with_label(tmp_path, monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(run_eval, "_build_engine", lambda name: client)
    prefix = tmp_path / "out" / "synthetic_report"
    code = run_eval.main(
        [
            "--dataset",
            "synthetic",
            "--engine",
            "hippocampai",
            "--no-qa",
            "--cutoffs",
            "1,5,10",
            "--stats-samples",
            "20",
            "--fairness-track",
            "A_controlled_retrieval",
            "--output",
            str(prefix),
        ]
    )
    assert code == 0
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    csv_path = prefix.with_suffix(".csv")
    summary_path = tmp_path / "out" / "synthetic_report.summary.csv"
    for path in (json_path, md_path, csv_path, summary_path):
        assert path.exists()
    data = json.loads(json_path.read_text())
    assert data["provenance"]["config"]["result_label"] == "synthetic"
    assert data["provenance"]["config"]["fairness_track"] == "A_controlled_retrieval"
    assert data["provenance"]["engine"]["name"] == "hippocampai"
    assert "Result label:** synthetic" in md_path.read_text()
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == data["num_questions"] == 4
    assert "latency_ms" in rows[0]
    with summary_path.open() as handle:
        summary_rows = list(csv.DictReader(handle))
    assert any(row["scope"] == "overall" and row["metric"] == "recall_at_5" for row in summary_rows)


def test_metrics_helpers_and_latency_stats():
    assert hit_at_k(["a", "b"], ["b"], 1) == 0.0
    assert hit_at_k(["b", "a"], ["b"], 1) == 1.0
    assert average_precision_at_k(["a", "x", "b"], ["a", "b"], 3) == pytest.approx((1 + 2 / 3) / 2)
    assert complete_evidence_coverage(["a", "b"], ["a", "b"], 2) == 1.0
    assert complete_evidence_coverage(["a"], ["a", "b"], 2) == 0.0
    assert complete_evidence_coverage(["a"], [], 2) == 0.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    summary = latency_summary([1, 2, 3, 4, 5])
    assert summary["count"] == 5
    assert summary["p95"] == pytest.approx(4.8)
    assert latency_summary([])["p50"] is None

def test_ingest_batch_and_session_grouping_modes():
    sample = _session_samples()

    class BatchClient:
        def __init__(self) -> None:
            self.batch_calls = []

        def add_memories(self, memories, user_id):
            self.batch_calls.append((memories, user_id))
            return [
                SimpleNamespace(id=f"b-{len(self.batch_calls)}-{index}")
                for index, _item in enumerate(memories)
            ]

        def remember(self, **kwargs):  # pragma: no cover - must use batch path
            raise AssertionError("remember should not be called")

    batch_client = BatchClient()
    harness = EvalHarness(batch_client, engine_name="batch")
    mapping = harness._ingest(sample, "user", "fact", batch_size=2, ingest_mode="session")
    assert len(batch_client.batch_calls) == 1
    payload = batch_client.batch_calls[0][0]
    assert len(payload) == 2
    assert payload[0]["session_id"] == "s1"
    assert "Alice lives in Berlin" in payload[0]["text"]
    assert "allergic to peanuts" in payload[0]["text"]
    assert payload[1]["session_id"] == "s2"
    assert mapping["m1"] == mapping["m2"]
    assert mapping["m3"] != mapping["m1"]
    assert set(mapping) == {"m1", "m2", "m3"}

    class SequentialClient:
        def __init__(self) -> None:
            self.calls = []

        def remember(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(id=f"m-{len(self.calls)}")

    sequential = SequentialClient()
    turn_mapping = EvalHarness(sequential, engine_name="seq")._ingest(
        sample, "user", "fact", batch_size=1, ingest_mode="turn"
    )
    assert len(sequential.calls) == 3
    assert len(set(turn_mapping.values())) == 3
    assert all(call["session_id"] in {"s1", "s2"} for call in sequential.calls)

    with pytest.raises(ValueError):
        EvalHarness(sequential)._ingest(sample, "user", "fact", ingest_mode="invalid")

def test_cutoff_larger_than_k_retrieves_up_to_max_cutoff():
    class RecordingClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.requested_k: list[int] = []

        def recall(self, query: str, user_id: str, k: int):
            self.requested_k.append(k)
            return super().recall(query, user_id, k)

    sample = EvalSample(
        "large-cutoff",
        [EvalSession("s1", [EvalMessage("alice", "fact", "m1")])],
        [EvalQuestion("q", "query", "fact", "single_hop", ["m1"], evidence_sessions=["s1"])],
    )
    client = RecordingClient()
    report = EvalHarness(client, engine_name="fake").run(
        _Dataset(sample),
        EvalConfig(k=5, do_qa=False, cutoffs=(1, 5, 20), stats_samples=5),
    )
    assert client.requested_k == [20]
    assert report.k == 5
    assert report.cuts == [1, 5, 20]
    assert report.overall["recall_at_20"] == pytest.approx(1.0)
    assert report.overall["recall_at_k"] == pytest.approx(1.0)
    assert len(report.results[0].retrieved_ids or []) == 1  # only one stored record

def test_context_tokens_and_qa_context_use_configured_k_not_max_cutoff():
    class ManyClient(_FakeClient):
        def recall(self, query, user_id, k):
            rows = self.rows.get(user_id, [])
            return [SimpleNamespace(memory=memory, score=1.0) for memory in rows[:k]]

    class ContextJudge:
        def __init__(self) -> None:
            self.contexts: list[str] = []

        def answer_and_grade(self, question, gold, context):
            self.contexts.append(context)
            return "ok", True

    sample = EvalSample(
        "context-budget",
        [
            EvalSession(
                "s1",
                [EvalMessage("alice", f"record-{index:02d}", f"m{index}") for index in range(20)],
            )
        ],
        [EvalQuestion("q", "query", "record-00", "single_hop", ["m0"])],
    )
    client = ManyClient()
    judge = ContextJudge()
    report = EvalHarness(client, judge=judge).run(  # type: ignore[arg-type]
        _Dataset(sample),
        EvalConfig(
            k=5,
            do_qa=True,
            cutoffs=(1, 5, 20),
            stats_samples=5,
        ),
    )
    result = report.results[0]
    expected_context = "\n".join(
        f"- alice: record-{index:02d}" for index in range(5)
    )
    assert result.context_tokens == len(expected_context) // 4
    assert judge.contexts == [expected_context]
    assert result.cutoff_metrics["20"]["recall"] == pytest.approx(1.0)
    # Cutoff@20 still sees the larger candidate pool for retrieval scoring.
    assert len(result.retrieved_ids or []) == 20
    assert len(expected_context) // 4 < len(
        "\n".join(f"- alice: record-{index:02d}" for index in range(20))
    ) // 4



def test_explicit_qa_request_fails_when_no_judge_llm_is_configured(monkeypatch):
    monkeypatch.setattr(run_eval, "_build_engine", lambda name: _FakeClient())
    monkeypatch.setattr(run_eval, "_build_judge", lambda: None)
    # Explicit QA must fail rather than silently downgrading to retrieval-only.
    assert run_eval.main(["--dataset", "synthetic", "--k", "5"]) == 2


def _wait_for_timeout_pool_idle(timeout: float = 3.0) -> dict[str, object]:
    deadline = time.time() + timeout
    stats = timeout_executor_stats()
    while (stats.get("inflight") or 0) and time.time() < deadline:
        time.sleep(0.01)
        stats = timeout_executor_stats()
    return stats


def test_timeout_executor_bounded_worker_reuse():
    shutdown_timeout_executor(wait=True)
    try:
        stats = configure_timeout_executor(max_workers=2)
        assert stats["max_workers"] == 2
        thread_ids: set[int] = set()
        for index in range(6):
            def work(value: int = index) -> int:
                thread_ids.add(threading.get_ident())
                return value

            result, elapsed_ms, error = _call_with_timeout(work, timeout_sec=2.0)
            assert result == index
            assert error is None
            assert elapsed_ms >= 0.0
        assert 1 <= len(thread_ids) <= 2
        stats = _wait_for_timeout_pool_idle()
        assert stats["submitted"] >= 6
        assert stats["completed"] >= 6
        assert stats["timeouts"] == 0
        assert stats["abandoned_workers"] == 0
        assert stats["threads"] <= 2
    finally:
        shutdown_timeout_executor(wait=True)


def test_timeout_return_abandoned_tracking_and_subsequent_call_work():
    shutdown_timeout_executor(wait=True)
    release = threading.Event()
    started = threading.Event()
    try:
        configure_timeout_executor(max_workers=2)
        started_at = time.perf_counter()

        def slow() -> str:
            started.set()
            release.wait(5.0)
            return "slow"

        result, elapsed_ms, error = _call_with_timeout(slow, timeout_sec=0.05)
        assert result is None
        assert error is not None and "timeout" in error
        assert started.wait(1.0)
        assert 40.0 <= elapsed_ms < 1500.0
        assert (time.perf_counter() - started_at) < 1.5

        stats = timeout_executor_stats()
        assert stats["max_workers"] == 2
        assert stats["timeouts"] == 1
        assert stats["abandoned_workers"] == 1
        assert stats["active_workers"] == 1

        # One slot is occupied by the abandoned worker; another reused worker
        # still serves subsequent calls without creating a third thread.
        result2, _elapsed2, error2 = _call_with_timeout(lambda: "ok", timeout_sec=2.0)
        assert result2 == "ok"
        assert error2 is None
        stats = timeout_executor_stats()
        assert stats["threads"] <= 2
        assert stats["abandoned_workers"] == 1
    finally:
        release.set()
        stats = _wait_for_timeout_pool_idle()
        assert stats["abandoned_workers"] == 0
        assert stats["active_workers"] == 0
        shutdown_timeout_executor(wait=True)


def test_timeout_executor_does_not_create_unbounded_threads():
    shutdown_timeout_executor(wait=True)
    release = threading.Event()
    try:
        configure_timeout_executor(max_workers=2)
        baseline = threading.active_count()
        for _ in range(8):
            result, _elapsed, error = _call_with_timeout(
                lambda: release.wait(5.0), timeout_sec=0.02
            )
            assert result is None
            assert error is not None and "timeout" in error
        stats = timeout_executor_stats()
        assert stats["max_workers"] == 2
        assert stats["threads"] <= 2
        assert stats["abandoned_workers"] <= 2
        assert stats["active_workers"] <= 2
        assert stats["inflight"] <= 2
        assert stats["timeouts"] == 8
        assert stats["degraded"] == 0
        assert threading.active_count() <= baseline + 2
        # queued calls were cancelled rather than accumulating background work
        assert stats["cancelled"] >= 6
    finally:
        release.set()
        _wait_for_timeout_pool_idle()
        shutdown_timeout_executor(wait=True)


def test_shared_depth_ranking_protocol_is_explicitly_labeled():
    requested_k: list[int] = []

    class RecordingClient(_FakeClient):
        def recall(self, query: str, user_id: str, k: int):
            requested_k.append(k)
            return super().recall(query, user_id, k)

    sample = EvalSample(
        "shared-depth",
        [EvalSession("s1", [EvalMessage("alice", "fact", "m1")])],
        [EvalQuestion("q", "query", "fact", "single_hop", ["m1"], evidence_sessions=["s1"])],
    )
    report = EvalHarness(RecordingClient(), engine_name="fake").run(
        _Dataset(sample),
        EvalConfig(
            k=10,
            do_qa=False,
            cutoffs=(1, 5, 10, 20),
            stats_samples=5,
            result_label="preliminary",
            fairness_track="B_native_memory_engine",
        ),
    )
    # One request at the shared maximum depth; lower cutoffs are prefix slices.
    assert requested_k == [20]
    assert report.ranking_protocol == "shared_depth"
    assert report.ranking_requested_k == 20
    provenance = report.provenance
    assert provenance["ranking_protocol"] == "shared_depth"
    details = provenance["ranking_protocol_details"]
    assert details["protocol"] == "shared_depth"
    assert details["requested_k"] == 20
    assert details["cutoffs"] == [1, 5, 10, 20]
    assert details["configured_k"] == 10
    assert details["independent_k_requests"] is False
    assert "prefix slices" in details["note"]
    markdown = report.to_markdown()
    assert "Ranking protocol:** shared_depth" in markdown
    assert "requested_k=20" in markdown
    assert "not independent k-specific requests" in markdown
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert data["ranking_protocol"] == "shared_depth"
    assert data["ranking_requested_k"] == 20
    assert data["provenance"]["ranking_protocol_details"]["requested_k"] == 20
