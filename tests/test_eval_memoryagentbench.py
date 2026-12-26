"""Offline tests for the MemoryAgentBench dataset loader."""

from __future__ import annotations

import json

import pytest

from bench.eval.datasets import MemoryAgentBenchDataset, load_dataset

pytestmark = pytest.mark.unit


def test_loads_json_rows_and_chunks_context(tmp_path):
    path = tmp_path / "mab.json"
    path.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "context": "Document 1:\nFirst paragraph.\n\nSecond paragraph with facts.",
                        "questions": ["What is in the first paragraph?", "Second question?"],
                        "answers": [["first", "opening"], ["answer-2"]],
                        "metadata": {
                            "source": "factconsolidation_sh_6k",
                            "question_types": ["single_hop", "temporal"],
                            "qa_pair_ids": ["qa-1", "qa-2"],
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    sample = next(MemoryAgentBenchDataset(path, chunk_chars=30).load())
    assert sample.sample_id == "mab_0"
    assert len(sample.sessions) == 1
    assert sample.sessions[0].session_id == "mab_0:context"
    chunks = sample.sessions[0].messages
    assert len(chunks) >= 2
    assert all(msg.speaker == "context" for msg in chunks)
    assert all(len(msg.text) <= 30 for msg in chunks)
    assert [msg.msg_id for msg in chunks] == [f"mab_0:c{i}" for i in range(len(chunks))]

    assert [q.question_id for q in sample.questions] == ["qa-1", "qa-2"]
    assert sample.questions[0].answer == "first OR opening"
    assert sample.questions[0].category == "single_hop"
    assert sample.questions[1].category == "temporal"
    assert all(q.evidence == [] for q in sample.questions)


def test_loads_jsonl_with_json_encoded_fields_and_source_filter(tmp_path):
    path = tmp_path / "mab.jsonl"
    rows = [
        {
            "context": "One short context.",
            "questions": json.dumps(["Q1?", "Q2?"]),
            "answers": json.dumps([["A1"], ["A2a", "A2b"]]),
            "metadata": json.dumps(
                {
                    "source": "factconsolidation_sh_6k",
                    "question_ids": ["id-1", "id-2"],
                }
            ),
        },
        {
            "context": "Another context.",
            "questions": json.dumps(["Other?"]),
            "answers": json.dumps(["Other answer"]),
            "metadata": json.dumps({"source": "eventqa_65536"}),
        },
        {
            "context": "",
            "questions": ["ignored"],
            "answers": ["ignored"],
            "metadata": {"source": "factconsolidation_sh_6k"},
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    selected = list(MemoryAgentBenchDataset(path, source="factconsolidation_sh_6k").load())
    assert len(selected) == 1
    assert [q.question_id for q in selected[0].questions] == ["id-1", "id-2"]
    assert selected[0].questions[0].answer == "A1"
    assert selected[0].questions[1].answer == "A2a OR A2b"
    assert selected[0].questions[0].category == "factconsolidation_sh_6k"

    all_samples = list(MemoryAgentBenchDataset(path).load())
    assert len(all_samples) == 2
    assert all_samples[1].questions[0].category == "eventqa_65536"


def test_long_context_splits_without_losing_text(tmp_path):
    path = tmp_path / "mab.json"
    long_paragraph = " ".join(f"word{i}" for i in range(80))
    path.write_text(
        json.dumps(
            [
                {
                    "context": long_paragraph,
                    "questions": ["q"],
                    "answers": ["a"],
                    "metadata": {},
                }
            ]
        ),
        encoding="utf-8",
    )
    sample = next(MemoryAgentBenchDataset(path, chunk_chars=50).load())
    joined = " ".join(msg.text for msg in sample.sessions[0].messages)
    assert joined.split() == long_paragraph.split()
    assert len(sample.sessions[0].messages) > 1


def test_huggingface_rows_wrapper_is_unwrapped(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "row_index": 0,
                        "row": {
                            "context": "Wrapped context.",
                            "questions": ["Wrapped?"],
                            "answers": [["Wrapped answer"]],
                            "metadata": {"source": "demo"},
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sample = next(MemoryAgentBenchDataset(path).load())
    assert sample.questions[0].question == "Wrapped?"
    assert sample.questions[0].answer == "Wrapped answer"


def test_parquet_loader_if_available(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    path = tmp_path / "mab.parquet"
    table = pa.Table.from_pylist(
        [
            {
                "context": "Parquet context.",
                "questions": [["What?"]],
                "answers": [["Answer"]],
                "metadata": [{"source": "test_source"}],
            }
        ]
    )
    pq.write_table(table, path)
    sample = next(MemoryAgentBenchDataset(path).load())
    assert sample.questions[0].answer == "Answer"
    assert sample.questions[0].category == "test_source"


def test_factory_and_validation(tmp_path):
    with pytest.raises(ValueError):
        load_dataset("memoryagentbench")
    with pytest.raises(ValueError):
        MemoryAgentBenchDataset(tmp_path / "x.json", chunk_chars=0)
    path = tmp_path / "sample.json"
    path.write_text("[]", encoding="utf-8")
    dataset = load_dataset("memoryagentbench", str(path))
    assert isinstance(dataset, MemoryAgentBenchDataset)
    assert list(dataset.load()) == []
    with pytest.raises(ValueError, match="memoryagentbench"):
        load_dataset("missing", str(path))
