"""Phase B/D tests: calibrated rerank gating, budgets, profiles and fanout."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.calibration import (
    FEATURE_NAMES,
    CalibrationArtifact,
    PreRerankCalibrator,
    default_pre_rerank_calibrator,
)
from hippocampai.retrieval.rerank import Reranker, RerankTimeoutError
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


def _payload(doc_id: str, user_id: str, text: str, **overrides) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": "s1",
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": now,
        "updated_at": now,
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }
    payload.update(overrides)
    return payload


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points=None, search_by_collection=None, empty_collections=()):
        self.points = points or []
        self.search_calls: list[str] = []
        self.scroll_calls: list[str] = []
        self.search_by_collection = search_by_collection or {}
        self.empty_collections = set(empty_collections)

    def add(self, doc_id, payload, collection="facts"):
        self.points.append({"id": doc_id, "payload": payload, "collection": collection})

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        self.scroll_calls.append(collection_name)
        user_id = (filters or {}).get("user_id")
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]

    def scroll(self, collection_name, filters=None, limit=10000):
        return self.scroll_all(collection_name, filters=filters)[:limit]

    def search(self, collection_name, vector, limit=100, filters=None):
        self.search_calls.append(collection_name)
        user_id = (filters or {}).get("user_id")
        if collection_name in self.search_by_collection:
            return self.search_by_collection[collection_name][:limit]
        return [
            {"id": p["id"], "score": 1.0 - i / 100.0, "payload": p["payload"]}
            for i, p in enumerate(self.points)
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ][:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["id"] in wanted
        ]

    def is_collection_empty(self, collection_name):
        return collection_name in self.empty_collections


class _StubEmbedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _RecordingReranker:
    def __init__(self, fail_timeout=False, reverse=False):
        self.calls: list[dict] = []
        self.fail_timeout = fail_timeout
        self.reverse = reverse

    def rerank(self, query, candidates, top_k=20):
        self.calls.append({"query": query, "ids": [c[0] for c in candidates], "top_k": top_k})
        rows = [(doc_id, text, score, 5.0) for doc_id, text, score in candidates]
        if self.reverse:
            rows = list(reversed(rows))
        return rows[:top_k]

    def rerank_with_budget(
        self,
        query,
        candidates,
        top_k=20,
        *,
        deadline=None,
        max_pairs=None,
        max_pair_tokens=None,
        queue_timeout_ms=None,
    ):
        self.calls.append(
            {
                "query": query,
                "ids": [c[0] for c in candidates],
                "top_k": top_k,
                "deadline": deadline,
                "max_pairs": max_pairs,
                "max_pair_tokens": max_pair_tokens,
                "queue_timeout_ms": queue_timeout_ms,
            }
        )
        if self.fail_timeout:
            raise RerankTimeoutError("deadline")
        rows = [(doc_id, text, score, 5.0) for doc_id, text, score in candidates]
        return rows[:top_k]


class _GraphStub:
    def __init__(self):
        self.calls = 0

    def search(self, *, query, user_id, top_k):
        self.calls += 1
        return []


def test_calibration_fit_metrics_and_packaged_artifact_are_validated():
    artifact = default_pre_rerank_calibrator().artifact
    assert artifact is not None
    assert artifact.feature_names == FEATURE_NAMES
    assert 0.0 < artifact.threshold < 1.0
    assert all(np.isfinite(coefficient) for coefficient in artifact.coefficients)
    assert 0.0 <= artifact.validation.get("brier", 1.0) < 0.2
    assert artifact.provenance.get("note")

    samples = [
        ({"top_score": 0.9, "margin": 0.3, "exact_match": 1.0, "query_coverage": 0.8}, 1.0),
        ({"top_score": 0.8, "margin": 0.2, "exact_match": 1.0, "query_coverage": 0.6}, 1.0),
        ({"top_score": 0.4, "margin": 0.02, "exact_match": 0.0, "query_coverage": 0.2}, 0.0),
        ({"top_score": 0.3, "margin": 0.01, "exact_match": 0.0, "query_coverage": 0.1}, 0.0),
    ]
    fitted = PreRerankCalibrator.fit(samples, iterations=200, l2=0.01, threshold=0.7)
    metrics = PreRerankCalibrator.metrics(fitted, samples)
    assert metrics["brier"] < 0.1
    assert 0.0 <= metrics["ece"] <= 1.0
    reloaded = CalibrationArtifact.from_dict(fitted.to_dict())
    assert reloaded.coefficients == fitted.coefficients


def test_exact_identifier_bypass_and_calibrated_gate_skip_rerank(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "Order INV-2026-0042 ships today."))
    qdrant.add("m2", _payload("m2", "alice", "Order INV-2026-0099 ships tomorrow."))
    reranker = _RecordingReranker()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=reranker,
        calibration_path=str(tmp_path / "missing-calibration.json"),
        rerank_exact_bypass=True,
    )
    results = retriever.retrieve(
        "INV-2026-0042", "alice", k=2, search_mode=SearchMode.HYBRID
    )
    assert results and results[0].memory.id == "m1"
    assert reranker.calls == []
    assert results[0].breakdown["rerank_skipped"] == "exact_match"
    assert results[0].breakdown["rerank_calls"] == 0
    assert results[0].breakdown["rerank_pairs"] == 0

    # A validated high-confidence artifact skips reranking for non-exact queries.
    high_artifact = {
        "feature_names": list(FEATURE_NAMES),
        "coefficients": [10.0, 0.0, 0.0, 0.0, 0.0],
        "intercept": 5.0,
        "threshold": 0.5,
        "validation": {"brier": 0.05, "ece": 0.02},
        "provenance": {"dataset": "unit-test"},
    }
    high_path = tmp_path / "high.json"
    high_path.write_text(json.dumps(high_artifact))
    skip_retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(
            points=[
                {
                    "id": "d1",
                    "payload": _payload("d1", "alice", "A similar memory note."),
                    "collection": "facts",
                },
                {
                    "id": "d2",
                    "payload": _payload("d2", "alice", "Another similar note."),
                    "collection": "facts",
                },
            ]
        ),
        embedder=_StubEmbedder(),
        reranker=(skip_reranker := _RecordingReranker()),
        calibration_path=str(high_path),
    )
    results = skip_retriever.retrieve("similar memory", "alice", k=2)
    assert results
    assert skip_reranker.calls == []
    assert results[0].breakdown["rerank_skipped"] == "calibrated_confidence"
    assert results[0].breakdown["pre_rerank_confidence"] >= 0.5

    low_path = tmp_path / "low.json"
    low_path.write_text(json.dumps({**high_artifact, "intercept": -20.0}))
    force_retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(
            points=[
                {
                    "id": "d1",
                    "payload": _payload("d1", "alice", "A similar memory note."),
                    "collection": "facts",
                }
            ]
        ),
        embedder=_StubEmbedder(),
        reranker=(force_reranker := _RecordingReranker()),
        calibration_path=str(low_path),
        rerank_max_candidates=5,
    )
    forced = force_retriever.retrieve("similar memory", "alice", k=1)
    assert forced
    assert len(force_reranker.calls) == 1
    assert forced[0].breakdown["reranking_enabled"] is True
    assert forced[0].breakdown["rerank_calls"] == 1
    assert forced[0].breakdown["rerank_pairs"] == 1


def test_rerank_deadline_timeout_falls_back_to_pre_rerank_order(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "First memory about gardens."))
    qdrant.add("m2", _payload("m2", "alice", "Second memory about kitchens."))
    low_path = tmp_path / "low.json"
    low_path.write_text(
        json.dumps(
            {
                "feature_names": list(FEATURE_NAMES),
                "coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
                "intercept": -5.0,
                "threshold": 0.5,
                "validation": {},
            }
        )
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(fail_timeout=True),
        calibration_path=str(low_path),
        rerank_max_candidates=4,
        rerank_deadline_ms=5.0,
    )
    results = retriever.retrieve("gardens", "alice", k=2, enable_reranking=True)
    assert results
    assert results[0].breakdown["rerank_skipped"] == "deadline_timeout"
    assert results[0].breakdown["reranking_enabled"] is False
    assert results[0].breakdown["rerank_calls"] == 1


def test_profile_routing_fast_skips_graph_and_rerank_and_collection_fanout_is_routed():
    graph = _GraphStub()
    reranker = _RecordingReranker()
    qdrant = _FakeQdrant(
        points=[
            {
                "id": "f1",
                "payload": _payload("f1", "alice", "Alice works in Raleigh."),
                "collection": "facts",
            }
        ],
        search_by_collection={
            "facts": [{"id": "f1", "score": 0.9, "payload": _payload("f1", "alice", "Alice works in Raleigh.")}],
            "prefs": [],
        },
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=reranker,
        graph_retriever=graph,
        calibration_path="/nonexistent.json",
    )
    fast = retriever.retrieve(
        "Where does Alice work?",
        "alice",
        k=3,
        search_mode=SearchMode.GRAPH_HYBRID,
        profile="fast",
    )
    assert fast
    assert graph.calls == 0
    assert reranker.calls == []
    assert qdrant.search_calls == ["facts"]
    assert fast[0].breakdown["profile"] == "fast"

    qdrant.search_calls.clear()
    qdrant.empty_collections.add("prefs")
    pref_query = retriever.retrieve(
        "Which editor does Alice like?",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        profile="fast",
    )
    assert pref_query
    assert qdrant.search_calls == ["facts"]

    # Missing primary collection data falls back to the other collection only
    # when the routed primary is genuinely empty.
    qdrant2 = _FakeQdrant(
        points=[
            {
                "id": "p1",
                "payload": _payload("p1", "alice", "Alice prefers VS Code."),
                "collection": "prefs",
            }
        ]
    )
    retriever2 = HybridRetriever(
        qdrant_store=qdrant2,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        calibration_path="/nonexistent.json",
    )
    fallback = retriever2.retrieve(
        "Where does Alice work?", "alice", k=3, profile="fast"
    )
    assert fallback
    assert qdrant2.search_calls == ["facts", "prefs"]


def test_deep_profile_runs_bounded_graph_and_reranker(tmp_path):
    graph = _GraphStub()
    reranker = _RecordingReranker()
    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "Alice works in Raleigh."))
    low_path = tmp_path / "low.json"
    low_path.write_text(
        json.dumps(
            {
                "feature_names": list(FEATURE_NAMES),
                "coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
                "intercept": -5.0,
                "threshold": 0.5,
                "validation": {},
            }
        )
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=reranker,
        graph_retriever=graph,
        calibration_path=str(low_path),
        top_k_qdrant=30,
        rerank_max_candidates=20,
        profile="deep",
        rerank_deadline_ms=500.0,
    )
    results = retriever.retrieve(
        "Where does Alice work?",
        "alice",
        k=3,
        search_mode=SearchMode.GRAPH_HYBRID,
        profile="deep",
    )
    assert results
    assert graph.calls == 1
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["deadline"] is not None
    assert reranker.calls[0]["max_pair_tokens"] == retriever.rerank_max_pair_tokens
    assert results[0].breakdown["profile"] == "deep"


def test_reranker_preload_pair_truncation_and_stats(monkeypatch):
    import hippocampai.retrieval.rerank as rerank_module

    captures: list[list[list[str]]] = []

    class FakeModel:
        def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=False):
            captures.append(pairs)
            return [1.0 for _ in pairs]

    monkeypatch.setattr(rerank_module, "load_model_local_first", lambda *a, **k: FakeModel())
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())
    reranker = Reranker(
        model_name="fake-preload",
        cache_ttl=0,
        preload=True,
        max_pair_tokens=20,
        batch_size=4,
        backend="onnx",
        int8=False,
    )
    assert reranker.is_ready
    assert reranker.stats()["load_ms"] >= 0.0
    assert reranker.stats()["backend"] == "onnx"
    captures.clear()
    long_text = "word " * 200
    rows = reranker.rerank(
        "q",
        [("m1", long_text, 0.5), ("m2", "short", 0.4), ("m3", "extra", 0.3)],
        top_k=2,
        max_pairs=2,
    )
    assert len(rows) == 2
    assert len(captures) == 1 and len(captures[0]) == 2
    assert all(len(pair[1]) <= 80 for pair in captures[0])
    stats = reranker.stats()
    assert stats["calls"] == 1
    assert stats["predict_pairs"] == 2
    assert stats["candidate_pairs"] == 2
    assert stats["max_observed_pairs"] == 2


def test_qdrant_search_pushes_lifecycle_visibility_filters():
    class FakeClient:
        def __init__(self):
            self.filter = None

        def query_points(self, **kwargs):
            self.filter = kwargs["query_filter"]
            return type("Response", (), {"points": []})()

    store = QdrantStore.__new__(QdrantStore)
    store.client = FakeClient()
    store.ef_search = 0
    store.search(
        "facts",
        np.array([0.1, 0.2], dtype=np.float32),
        filters={"user_id": "alice"},
    )
    must_not = store.client.filter.must_not
    keys = {condition.key for condition in must_not}
    assert {
        "is_deleted",
        "is_archived",
        "metadata.retracted",
        "metadata.quarantined",
        "metadata.trust.quarantined",
        "metadata.lineage_invalid",
        "metadata.lineage_status",
    } <= keys


class _NoCache:
    def get(self, key):
        return None

    def set(self, key, value):
        return None

def test_automatic_profile_selects_fast_balanced_deep_by_query_shape():
    retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(),
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        profile="automatic",
        calibration_path="/nonexistent.json",
    )
    assert retriever._resolve_profile("Where does Alice work?") == "balanced"
    assert (
        retriever._resolve_profile("Compare both sessions timeline for Alice")
        == "deep"
    )
    assert retriever._resolve_profile("When did Alice update her address?") == "deep"
    assert retriever._resolve_profile("Find order number 12345") == "fast"
    assert retriever._resolve_profile("What is alice@example.com?") == "fast"
    # Explicit profile overrides automatic selection.
    assert retriever._resolve_profile("Where does Alice work?", profile="fast") == "fast"
    assert retriever._resolve_profile("Where does Alice work?", profile="deep") == "deep"
    # Budget resolution treats direct automatic fallback as balanced.
    assert retriever._profile_budget(5, "automatic") == retriever._profile_budget(5, "balanced")

def test_balanced_profile_searches_both_collections_for_auto_categorized_evidence():
    qdrant = _FakeQdrant(
        points=[
            {
                "id": "f1",
                "payload": _payload("f1", "alice", "Alice works in Raleigh."),
                "collection": "facts",
            },
            {
                "id": "p1",
                "payload": _payload("p1", "alice", "Alice set a charity 5K personal best."),
                "collection": "prefs",
            },
        ]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        calibration_path="/nonexistent.json",
        profile="balanced",
    )
    results = retriever.retrieve("Where does Alice work?", "alice", k=5)
    assert qdrant.search_calls == ["facts", "prefs"]
    assert {result.memory.id for result in results} == {"f1", "p1"}

    qdrant.search_calls.clear()
    fast = retriever.retrieve("Where does Alice work?", "alice", k=5, profile="fast")
    assert qdrant.search_calls == ["facts"]
    assert {result.memory.id for result in fast} == {"f1"}

