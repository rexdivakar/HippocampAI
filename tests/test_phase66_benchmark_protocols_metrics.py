"""Phase 66: official benchmark protocol registry and complete resource/cost metrics."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.eval import protocols
from bench.eval.datasets import (
    EvalDataset,
    EvalMessage,
    EvalQuestion,
    EvalSample,
    EvalSession,
    MemoryAgentBenchDataset,
)
from bench.eval.harness import EvalConfig, EvalHarness
from bench.eval.run_beir import run_beir
from bench.eval.run_eval import _write_csvs

pytestmark = pytest.mark.unit


class _TinyDataset(EvalDataset):
    name = "synthetic"
    source = "unit fixture"
    source_url = None
    license = "internal test fixture"
    license_url = None
    official_protocol = "internal protocol test"

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = path

    def load(self):
        session = EvalSession(
            session_id="s1",
            messages=[
                EvalMessage(speaker="alice", text="Alice likes tea.", msg_id="m1"),
                EvalMessage(speaker="alice", text="Alice likes coffee.", msg_id="m2"),
            ],
        )
        yield EvalSample(
            sample_id="sample-1",
            sessions=[session],
            questions=[
                EvalQuestion(
                    question_id="q1",
                    question="What does Alice like?",
                    answer="tea",
                    category="synthetic",
                    evidence=["m1"],
                )
            ],
        )


class _TinyClient:
    def __init__(self) -> None:
        self.memories: list[dict] = []

    def remember(self, text: str, user_id: str, session_id: str, type: str = "fact"):
        memory_id = f"mem-{len(self.memories) + 1}"
        self.memories.append(
            {"id": memory_id, "text": text, "user_id": user_id, "session_id": session_id}
        )
        return SimpleNamespace(
            id=memory_id, text=text, user_id=user_id, session_id=session_id
        )

    def recall(self, query: str, user_id: str, k: int = 10):
        results = []
        for row in self.memories:
            if row["user_id"] != user_id:
                continue
            results.append(
                SimpleNamespace(
                    memory=SimpleNamespace(
                        id=row["id"],
                        text=row["text"],
                        user_id=row["user_id"],
                        session_id=row["session_id"],
                    ),
                    score=1.0,
                    breakdown={"profile": "balanced"},
                )
            )
        return results[:k]


def test_eval_report_includes_resources_token_and_cost_accounting(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_COST_INPUT_PER_MILLION_USD", raising=False)
    monkeypatch.delenv("BENCH_COST_OUTPUT_PER_MILLION_USD", raising=False)
    harness = EvalHarness(_TinyClient(), judge=None, engine_name="unit")
    config = EvalConfig(
        k=2,
        do_qa=False,
        max_samples=1,
        max_questions_per_sample=1,
        cutoffs=(1, 2),
        stats_samples=10,
    )
    report = harness.run(_TinyDataset(), config)
    resources = report.resources
    assert resources["peak_rss_mb"] >= 0
    assert resources["cpu_total_sec"] >= 0
    assert resources["wall_sec"] >= 0
    assert math.isfinite(resources["peak_rss_mb"])
    costs = report.costs
    assert costs["currency"] == "USD"
    assert costs["ingestion_content_tokens_total"] > 0
    assert costs["retrieval_context_tokens_total"] >= 0
    assert costs["qa_answer_tokens_total"] == 0
    assert costs["pricing_status"] == "provider_pricing_not_configured"
    assert costs["estimated_total_cost_usd"] is None

    markdown = report.to_markdown()
    assert "## Resources" in markdown
    assert "## Cost and token accounting" in markdown
    assert "provider_pricing_not_configured" in markdown

    prefix = tmp_path / "out" / "report"
    prefix.parent.mkdir(parents=True)
    _write_csvs(report, prefix)
    with prefix.with_name("report.summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    scopes = {row["scope"] for row in rows}
    assert "resource" in scopes and "cost" in scopes
    assert any(row["metric"] == "retrieval_context_tokens_total" for row in rows)

    # Explicitly configured rates produce a bounded proxy estimate, never a
    # fabricated provider bill when rates are absent.
    monkeypatch.setenv("BENCH_COST_INPUT_PER_MILLION_USD", "1.0")
    monkeypatch.setenv("BENCH_COST_OUTPUT_PER_MILLION_USD", "2.0")
    priced = EvalHarness(_TinyClient(), judge=None, engine_name="unit").run(
        _TinyDataset(), config
    )
    assert priced.costs["pricing_status"] == "configured_proxy_rates"
    assert isinstance(priced.costs["estimated_total_cost_usd"], float)
    assert priced.costs["estimated_total_cost_usd"] >= 0


def test_protocol_registry_verifies_supported_and_blocks_unavailable_longmemeval_m(capsys):
    payload = protocols.protocol_status()
    assert payload["registry"] == "hippocampai-benchmark-protocols-v1"
    expected = {"longmemeval", "locomo", "beir", "memoryagentbench", "longmemeval_m"}
    assert expected.issubset(payload["protocols"])
    json.dumps(payload, sort_keys=True, allow_nan=False)

    longmemeval_m = payload["protocols"]["longmemeval_m"]
    assert longmemeval_m["status"] == "BLOCKED"
    assert longmemeval_m["supported_metrics"] == []
    assert longmemeval_m["dataset_loader"] is None
    assert "obtain" in longmemeval_m["reproduction"].lower()

    for name in ("longmemeval", "locomo", "beir", "memoryagentbench"):
        spec = payload["protocols"][name]
        assert spec["status"] == "IMPLEMENTED"
        assert spec["source_url"]
        assert spec["official_protocol"]
        assert spec["supported_metrics"]
        assert spec["qa_requires_judge"] is bool(name in {"longmemeval", "locomo", "memoryagentbench"})

    assert protocols.main(["--status", "--protocol", "locomo"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(printed["protocols"]) == {"locomo"}


def test_memoryagentbench_loader_preserves_unevaluated_evidence_and_competency(tmp_path):
    source = tmp_path / "mab.jsonl"
    row = {
        "context": "Fact one is alpha.\n\nFact two is beta.",
        "questions": ["What is the value of fact one?", "What is the value of fact two?"],
        "answers": [["alpha"], ["beta"]],
        "metadata": {"source": "factconsolidation_sh_6k", "qa_pair_ids": ["p1", "p2"]},
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = MemoryAgentBenchDataset(source, source="factconsolidation_sh_6k", chunk_chars=64)
    samples = list(dataset.load())
    assert len(samples) == 1
    sample = samples[0]
    assert sample.sessions and sample.sessions[0].messages
    assert len(sample.questions) == 2
    assert all(question.evidence == [] for question in sample.questions)
    assert all(question.category == "factconsolidation_sh_6k" for question in sample.questions)
    assert sample.questions[0].answer == "alpha"


def test_beir_full_report_also_has_resource_and_cost_metrics(tmp_path):
    root = tmp_path / "beir"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "title": "Tea", "text": "Tea contains caffeine."})
        + "\n"
        + json.dumps({"_id": "d2", "title": "Coffee", "text": "Coffee is brewed."})
        + "\n",
        encoding="utf-8",
    )
    (root / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "caffeine tea"}) + "\n", encoding="utf-8"
    )
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    payload = run_beir(
        root=root,
        engine_name="bm25_sparse",
        cutoffs=(1, 2),
        k=2,
        stats_samples=10,
        result_label="adapted",
        fairness_track="A_controlled_retrieval",
        evaluation_class="smoke_test",
    )
    assert payload["overall"]["recall_at_1"] == 1.0
    assert payload["resources"]["peak_rss_mb"] >= 0
    assert payload["costs"]["ingestion_content_tokens_total"] > 0
    assert payload["costs"]["pricing_status"] in {
        "provider_pricing_not_configured",
        "configured_proxy_rates",
    }
