"""Offline tests for controlled Track A local retrieval baselines."""

from __future__ import annotations

import numpy as np
import pytest

from bench.eval.engines import ENGINE_SPECS, ENGINES, build_engine, engine_availability
from bench.eval.engines.baselines import (
    BM25SparseAdapter,
    DenseSparseHybridAdapter,
    NoMemoryAdapter,
    QdrantDenseAdapter,
    RawHistoryAdapter,
)

pytestmark = pytest.mark.unit


class _DeterministicEmbedder:
    model_name = "deterministic-test-embedder"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(self.dim, dtype=float)
            for token in text.lower().split():
                for char in token:
                    vector[ord(char) % self.dim] += 1.0
            rows.append(vector)
        return np.asarray(rows)


def test_bm25_sparse_retrieval_prefers_matching_terms_and_isolates_users():
    adapter = BM25SparseAdapter()
    adapter.remember("Alice visited Berlin and ate pasta", "alice", "s1")
    adapter.remember("Bob painted a sunrise near Kyoto", "alice", "s2")
    adapter.remember("Berlin is mentioned only for Bob", "bob", "s3")

    results = adapter.recall("Where did Alice visit in Berlin?", "alice", k=5)
    assert [result.memory.text for result in results][0].startswith("Alice visited Berlin")
    assert all(result.score > 0 for result in results)
    assert len(results) == 1  # zero-scoring docs are not returned by sparse-only search

    bob_results = adapter.recall("Where did Alice visit in Berlin?", "bob", k=5)
    assert [result.memory.text for result in bob_results] == [
        "Berlin is mentioned only for Bob"
    ]
    assert adapter.recall("anything", "nobody", k=5) == []
    assert adapter.engine_metadata["controlled_records"] is True


def test_qdrant_dense_only_retrieval_filters_user_and_exposes_metadata():
    adapter = QdrantDenseAdapter(_DeterministicEmbedder(), collection_name="test_qdrant_dense")
    remembered = adapter.remember("alpha beta gamma", "alice", "s1")
    adapter.remember("delta epsilon zeta", "alice", "s2")
    adapter.remember("alpha beta gamma", "bob", "s3")

    results = adapter.recall("alpha beta gamma", "alice", k=5)
    assert results
    assert results[0].memory.id == remembered.id
    assert results[0].memory.text == "alpha beta gamma"
    assert all("bob" not in result.memory.text for result in results)
    assert results[0].score == pytest.approx(1.0, abs=1e-4)

    bob_results = adapter.recall("alpha beta gamma", "bob", k=5)
    assert len(bob_results) == 1
    assert adapter.recall("alpha", "unknown-user", k=5) == []
    assert adapter.package_name == "qdrant-client"
    assert adapter.engine_metadata["paradigm"] == "dense_vector_only"
    assert adapter.engine_metadata["controlled_records"] is True


def test_hybrid_fuses_dense_and_sparse_and_validates_weights():
    adapter = DenseSparseHybridAdapter(
        _DeterministicEmbedder(),
        dense_weight=0.5,
        sparse_weight=0.5,
    )
    adapter.remember("Berlin travel notes", "alice")
    adapter.remember("unrelated cooking recipe", "alice")
    results = adapter.recall("Berlin", "alice", k=5)
    assert results[0].memory.text == "Berlin travel notes"
    assert adapter.engine_metadata["fusion"] == "minmax_normalized_weighted_score"

    sparse_only = DenseSparseHybridAdapter(
        _DeterministicEmbedder(), dense_weight=0.0, sparse_weight=1.0
    )
    sparse_only.remember("Berlin travel notes", "alice")
    sparse_only.remember("unrelated cooking recipe", "alice")
    sparse_only_results = sparse_only.recall("Berlin", "alice", k=5)
    assert [result.memory.text for result in sparse_only_results] == ["Berlin travel notes"]

    with pytest.raises(ValueError):
        DenseSparseHybridAdapter(dense_weight=0.0, sparse_weight=0.0)
    with pytest.raises(ValueError):
        DenseSparseHybridAdapter(dense_weight=-1.0, sparse_weight=1.0)


def test_raw_history_recency_and_no_memory_lower_bound():
    history = RawHistoryAdapter()
    history.remember("first", "alice")
    history.remember("second", "alice")
    history.remember("bob first", "bob")
    assert [result.memory.text for result in history.recall("ignored", "alice", k=5)] == [
        "second",
        "first",
    ]
    assert [result.memory.text for result in history.recall("ignored", "alice", k=1)] == [
        "second"
    ]
    assert history.recall("ignored", "alice", k=0) == []

    no_memory = NoMemoryAdapter()
    saved = no_memory.remember("anything", "alice")
    assert saved.id
    assert no_memory.recall("anything", "alice", k=5) == []


def test_registry_availability_and_annotation_metadata():
    assert set(ENGINE_SPECS) == set(ENGINES)
    assert {
        "dense_qdrant",
        "bm25_sparse",
        "dense_sparse_hybrid",
        "raw_history",
        "no_memory",
    }.issubset(ENGINES)

    availability = engine_availability()
    assert availability["bm25_sparse"]["available"] is True
    assert availability["bm25_sparse"]["fairness_track"] == "A_controlled_retrieval"
    assert availability["hippocampai"]["fairness_track"] == "B_native_memory_engine"
    assert availability["zep"]["requires_credentials"] is True
    for engine in availability.values():
        assert isinstance(engine["available"], bool)
        assert engine["label"]

    engine = build_engine("bm25_sparse")
    assert engine.engine_name == "bm25_sparse"
    assert engine.engine_metadata["fairness_track"] == "A_controlled_retrieval"
    assert engine.engine_metadata["controlled_records"] is True
    with pytest.raises(ValueError):
        build_engine("does-not-exist")
