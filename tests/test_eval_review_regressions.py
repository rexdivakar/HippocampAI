"""Regression tests for the evaluation methodology; no models or databases."""

import json
from types import SimpleNamespace

from bench.eval.datasets import (
    EvalMessage,
    EvalSample,
    EvalSession,
    LocomoDataset,
    LongMemEvalDataset,
)
from bench.eval.harness import EvalConfig, EvalHarness, QuestionResult
from bench.eval.judge import LLMJudge
from bench.eval.metrics import precision_at_k


def test_precision_missing_slots_are_misses():
    assert precision_at_k(["a"], ["a"], 5) == 0.2


def test_longmem_turn_evidence_and_session_dates(tmp_path):
    path = tmp_path / "longmem.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q",
                    "question": "when?",
                    "answer": "May",
                    "haystack_session_ids": ["s"],
                    "haystack_dates": ["2025-05-01"],
                    "answer_session_ids": ["s"],
                    "haystack_sessions": [
                        [{"content": "unrelated"}, {"content": "May", "has_answer": True}]
                    ],
                }
            ]
        )
    )
    sample = next(LongMemEvalDataset(path).load())
    assert sample.questions[0].evidence == ["s:1"]
    assert all(m.timestamp == "2025-05-01" for m in sample.iter_messages())


def test_caption_only_turn_is_preserved(tmp_path):
    path = tmp_path / "locomo.json"
    path.write_text(
        json.dumps(
            [
                {
                    "conversation": {"session_1": [{"dia_id": "D1", "blip_caption": "a dog"}]},
                    "qa": [{"question": "what?", "answer": "dog", "evidence": ["D1"]}],
                }
            ]
        )
    )
    sample = next(LocomoDataset(path).load())
    assert "a dog" in sample.sessions[0].messages[0].text


def test_timestamp_reaches_ingest():
    inputs = []

    def remember(**kwargs):
        inputs.append(kwargs)
        return SimpleNamespace(id="saved")

    sample = EvalSample(
        "sample", [EvalSession("s", [EvalMessage("alice", "a fact", "id", "2025-05-01")])], []
    )
    result = EvalHarness(SimpleNamespace(remember=remember))._ingest(sample, "user", "fact")
    assert result == {"id": "saved"}
    assert "[2025-05-01]" in inputs[0]["text"]


def test_no_evidence_or_judge_is_null_in_strict_report():
    report = EvalHarness._build_report(
        "test", EvalConfig(), 1, [QuestionResult("q", "category", 0, 0, 0, 0, False)], 1.0
    )
    data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert data["overall"]["qa_accuracy"] is None
    assert data["overall"]["recall_at_k"] is None
    assert data["by_category"]["category"]["qa_accuracy"] is None
    assert report.to_markdown()


def test_judge_outage_and_abstention():
    class Provider:
        def __init__(self, answers):
            self.answers = iter(answers)

        def generate(self, **kwargs):
            value = next(self.answers)
            if isinstance(value, Exception):
                raise value
            return value

    assert LLMJudge(Provider([""])).answer_and_grade("q", "gold", "") == ("", None)
    assert LLMJudge(Provider([RuntimeError("outage")])).answer_and_grade("q", "gold", "") == (
        "",
        None,
    )
    assert LLMJudge(Provider(["NO ANSWER", "CORRECT"])).answer_and_grade("q", "NO ANSWER", "") == (
        "NO ANSWER",
        True,
    )
    assert LLMJudge(Provider(["answer", ""])).answer_and_grade("q", "gold", "") == ("answer", None)
