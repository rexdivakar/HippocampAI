"""Phase 32: real reranker deadlines, evidence-span accounting and token budgets."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bench.eval.datasets import EvalMessage, EvalQuestion, EvalSample, EvalSession
from bench.eval.harness import EvalConfig, EvalHarness
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.rerank import Reranker, RerankTimeoutError
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def is_collection_empty(self, collection_name):
        return False

    def search(self, collection_name, vector, limit=100, filters=None):
        return [
            {
                "id": "d1",
                "score": 0.9,
                "payload": {
                    "id": "d1",
                    "user_id": "alice",
                    "text": "alpha first candidate",
                    "type": "fact",
                    "session_id": "s1",
                    "importance": 5.0,
                    "confidence": 0.9,
                    "tags": [],
                    "created_at": "2025-05-01T00:00:00+00:00",
                    "updated_at": "2025-05-01T00:00:00+00:00",
                    "metadata": {},
                    "is_deleted": False,
                    "is_archived": False,
                },
            }
        ][:limit]

    def get_many(self, collection_name, ids):
        return []

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        return []


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


def test_reranker_real_deadline_returns_fast_and_bounds_abandoned_worker(monkeypatch):
    import hippocampai.retrieval.rerank as rerank_module

    release = threading.Event()
    started = threading.Event()

    class SlowModel:
        def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=False):
            started.set()
            release.wait(timeout=2.0)
            return [1.0 for _ in pairs]

    monkeypatch.setattr(
        rerank_module, "load_model_local_first", lambda *args, **kwargs: SlowModel()
    )
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())
    reranker = Reranker(model_name="slow", cache_ttl=0, concurrency=1, queue_timeout_ms=100.0)
    started_at = time.perf_counter()
    try:
        with pytest.raises(RerankTimeoutError):
            reranker.rerank(
                "q",
                [("a", "text", 1.0)],
                top_k=1,
                deadline=time.perf_counter() + 0.05,
            )
        elapsed = time.perf_counter() - started_at
        assert elapsed < 0.5
        assert started.wait(timeout=1.0)
        stats = reranker.stats()
        assert stats["timeouts"] >= 1
        assert stats["abandoned"] >= 1
    finally:
        release.set()
        time.sleep(0.05)
        reranker.close()


def test_retriever_falls_back_quickly_when_reranker_deadline_is_exceeded(monkeypatch):
    import hippocampai.retrieval.rerank as rerank_module

    release = threading.Event()

    class SlowModel:
        def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=False):
            release.wait(timeout=2.0)
            return [1.0 for _ in pairs]

    monkeypatch.setattr(
        rerank_module, "load_model_local_first", lambda *args, **kwargs: SlowModel()
    )
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())
    reranker = Reranker(model_name="slow2", cache_ttl=0, concurrency=1)
    retriever = HybridRetriever(
        qdrant_store=_Qdrant(),
        embedder=_Embedder(),
        reranker=reranker,
        top_k_qdrant=10,
        top_k_final=10,
        rerank_max_candidates=5,
        rerank_deadline_ms=20.0,
        rerank_gating=False,
    )
    started = time.perf_counter()
    try:
        results = retriever.retrieve(
            "alpha", "alice", k=2, search_mode=SearchMode.HYBRID, enable_reranking=True
        )
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5
        assert results
        assert results[0].breakdown["rerank_skipped"] == "deadline_timeout"
    finally:
        release.set()
        time.sleep(0.05)
        reranker.close()


class _NoCache:
    def get(self, key):
        return None

    def set(self, key, value):
        return None


class _EvidenceClient:
    """Returns one session memory id whose excerpt contains only the first turn."""

    def __init__(self, excerpt: str) -> None:
        self.excerpt = excerpt
        self.rows: list[Any] = []

    def remember(self, text, user_id, session_id=None, type="fact"):
        memory = SimpleNamespace(id="doc-1", text=self.excerpt, session_id=session_id)
        if not self.rows:
            self.rows.append(memory)
        return self.rows[0]

    def recall(self, query, user_id, k):
        return [SimpleNamespace(memory=row, score=1.0) for row in self.rows[:k]]


class _Dataset:
    def __init__(self, sample: EvalSample) -> None:
        self.sample = sample
        self.name = "phase32-fixture"
        self.source = "unit fixture"
        self.source_url = None
        self.license = "internal test fixture"
        self.license_url = None
        self.official_protocol = None

    def load(self):
        yield self.sample


def test_returned_evidence_credit_requires_span_inside_returned_excerpt():
    sample = EvalSample(
        "excerpt",
        [
            EvalSession(
                "s1",
                [
                    EvalMessage("alice", "Alice lives in Berlin", "m1"),
                    EvalMessage("alice", "Alice is allergic to peanuts", "m2"),
                ],
            )
        ],
        [
            EvalQuestion(
                "q",
                "Where does Alice live and what is she allergic to?",
                "Berlin peanuts",
                "multi_hop",
                ["m1", "m2"],
                evidence_sessions=["s1"],
            )
        ],
    )
    client = _EvidenceClient(excerpt="alice: Alice lives in Berlin")
    report = EvalHarness(client, engine_name="evidence-fixture").run(  # type: ignore[arg-type]
        _Dataset(sample),
        EvalConfig(k=1, do_qa=False, cutoffs=(1,), stats_samples=5, ingest_mode="session"),
    )
    result = report.results[0]
    cutoff = result.cutoff_metrics["1"]
    assert cutoff["document_recall"] == pytest.approx(1.0)
    assert cutoff["recall"] == pytest.approx(1.0)  # turn evidence via mapped document
    assert cutoff["complete_evidence"] == 1.0
    # But the returned excerpt excluded the second source turn: no credit there.
    assert cutoff["returned_evidence_recall"] == pytest.approx(0.5)
    assert cutoff["complete_returned_evidence"] == 0.0
    assert result.returned_evidence_recall_at_k == pytest.approx(0.5)
    spans = {span["source_id"]: span for span in result.evidence_spans}
    assert spans["m1"]["in_returned_excerpt"] is True
    assert spans["m1"]["returned_char_start"] == 0
    assert spans["m1"]["returned_char_end"] == len("alice: Alice lives in Berlin")
    assert spans["m2"]["in_retrieved_document"] is True
    assert spans["m2"]["in_returned_excerpt"] is False
    assert spans["m2"]["returned_char_start"] is None
    assert spans["m2"]["source_char_start"] > spans["m1"]["source_char_start"]
    assert spans["m2"]["offset_unit"] == "character"
    json_report = report.to_dict()
    assert json_report["overall"]["returned_evidence_recall_at_k"] == pytest.approx(0.5)


def test_token_budget_coverage_limits_returned_evidence_and_records_budgets():
    sample = EvalSample(
        "budget",
        [EvalSession("s1", [EvalMessage("alice", "Alice lives in Berlin", "m1")])],
        [
            EvalQuestion(
                "q",
                "Where does Alice live?",
                "Berlin",
                "single_hop",
                ["m1"],
                evidence_sessions=["s1"],
            )
        ],
    )
    client = _EvidenceClient(excerpt="alice: Alice lives in Berlin")
    report = EvalHarness(client, engine_name="budget-fixture").run(  # type: ignore[arg-type]
        _Dataset(sample),
        EvalConfig(
            k=1,
            do_qa=False,
            cutoffs=(1,),
            stats_samples=5,
            ingest_mode="turn",
            token_budgets=(1, 1000),
        ),
    )
    result = report.results[0]
    assert report.by_token_budget["1"]["mean_results_included"] == 0.0
    assert report.by_token_budget["1"]["returned_evidence_recall"] == 0.0
    assert report.by_token_budget["1"]["complete_returned_evidence_coverage"] == 0.0
    assert report.by_token_budget["1000"]["mean_results_included"] == 1.0
    assert report.by_token_budget["1000"]["returned_evidence_recall"] == pytest.approx(1.0)
    assert report.by_token_budget["1000"]["complete_returned_evidence_coverage"] == 1.0
    assert result.token_budget_coverage["1"]["context_tokens_used"] == 0
    assert result.token_budget_coverage["1000"]["context_tokens_used"] > 0
    assert report.to_dict()["by_token_budget"]["1000"]["budget"] == 1000


def test_configured_answer_tokenizer_unavailable_is_explicit_error(monkeypatch):
    import transformers

    def fail(*args, **kwargs):
        raise OSError("missing tokenizer")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: fail()))
    harness = EvalHarness(object(), engine_name="fake")
    harness._answer_tokenizer_model = "missing-answer-model"
    harness._tokenizer_resolved = False
    with pytest.raises(RuntimeError, match="could not be loaded"):
        harness._count_context_tokens("hello")


def test_answer_tokenizer_provenance_is_labeled(monkeypatch):
    import transformers

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: FakeTokenizer()),
    )
    sample = EvalSample(
        "tok",
        [EvalSession("s1", [EvalMessage("alice", "Alice lives in Berlin", "m1")])],
        [
            EvalQuestion(
                "q", "Where?", "Berlin", "single_hop", ["m1"], evidence_sessions=["s1"]
            )
        ],
    )
    client = _EvidenceClient(excerpt="alice: Alice lives in Berlin")
    report = EvalHarness(client, engine_name="tok-fixture").run(  # type: ignore[arg-type]
        _Dataset(sample),
        EvalConfig(
            k=1,
            do_qa=False,
            cutoffs=(1,),
            stats_samples=5,
            answer_tokenizer_model="fake-answer-tokenizer",
            token_budgets=(4, 100),
        ),
    )
    assert report.provenance["context_token_counting"] == "answer_model_tokenizer"
    assert report.provenance["context_tokenizer"]["model"] == "fake-answer-tokenizer"
    assert report.provenance["context_tokenizer"]["estimated"] is False
    assert report.results[0].context_tokens == len("- alice: Alice lives in Berlin".split())
