"""Phase 48 bounded graph traversal filters and temporal truth-preservation tests."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hippocampai.graph.knowledge_graph import KnowledgeGraph
from hippocampai.models.bitemporal import FactStatus
from hippocampai.retrieval.graph_retriever import GraphRetriever

pytestmark = pytest.mark.unit


class _Recognizer:
    def __init__(self, entity_id: str = "alice") -> None:
        self.entity_id = entity_id

    def extract_entities(self, query: str):
        return [SimpleNamespace(entity_id=self.entity_id, confidence=0.9)]


def _graph_with_edges():
    graph = KnowledgeGraph()
    graph.graph.add_node(
        "entity-alice",
        node_type="entity",
        entity_id="alice",
        user_id="alice",
        confidence=1.0,
    )
    graph._entity_index["alice"] = "entity-alice"
    for memory_id, user_id in (("mem-1", "alice"), ("mem-2", "alice"), ("mem-bob", "bob")):
        graph.graph.add_node(memory_id, node_type="memory", user_id=user_id)
        graph._user_graphs[user_id].add(memory_id)
    graph.graph.add_edge(
        "entity-alice",
        "mem-1",
        relation="related_to",
        weight=0.9,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc).isoformat(),
        valid_to=datetime(2025, 1, 1, tzinfo=timezone.utc).isoformat(),
    )
    graph.graph.add_edge(
        "entity-alice",
        "mem-2",
        relation="contradicts",
        weight=0.4,
        recorded_at=datetime(2024, 6, 1, tzinfo=timezone.utc).isoformat(),
    )
    graph.graph.add_edge(
        "entity-alice",
        "mem-bob",
        relation="related_to",
        weight=1.0,
    )
    # Cycle back to entity should not cause unbounded traversal.
    graph.graph.add_edge("mem-1", "entity-alice", relation="related_to", weight=1.0)
    return graph


def test_graph_retriever_relation_confidence_temporal_and_tenant_filters():
    graph = _graph_with_edges()
    retriever = GraphRetriever(graph, _Recognizer(), max_depth=2)

    default = dict(retriever.search("alice", "alice", top_k=10))
    assert "mem-1" in default and "mem-2" in default
    assert "mem-bob" not in default

    filtered = dict(
        retriever.search(
            "alice",
            "alice",
            top_k=10,
            relation_types=["related_to"],
            min_confidence=0.8,
        )
    )
    assert "mem-1" in filtered
    assert "mem-2" not in filtered
    stats = retriever.last_search_stats
    assert stats["filtered_edges"] >= 2
    assert stats["filtered_nodes"] >= 1

    historical = dict(
        retriever.search(
            "alice",
            "alice",
            top_k=10,
            relation_types=["related_to"],
            as_of=datetime(2024, 3, 1, tzinfo=timezone.utc),
        )
    )
    assert "mem-1" in historical
    # mem-2 was not yet recorded at that as-of system time.
    assert "mem-2" not in historical

    expired = dict(
        retriever.search(
            "alice",
            "alice",
            top_k=10,
            relation_types=["related_to"],
            as_of=datetime(2025, 6, 1, tzinfo=timezone.utc),
        )
    )
    assert "mem-1" not in expired


def test_graph_retriever_fanout_cycle_and_deadline_budgets():
    graph = _graph_with_edges()
    retriever = GraphRetriever(graph, _Recognizer(), max_depth=3, max_nodes=50, max_edges=100)
    out = dict(retriever.search("alice", "alice", top_k=10, max_fanout=1))
    assert out  # strongest edge retained
    assert retriever.last_search_stats["edges_scanned"] <= 100

    expired = GraphRetriever(graph, _Recognizer(), max_depth=3, time_budget_ms=1000.0)
    result = expired.search(
        "alice",
        "alice",
        top_k=10,
        deadline=time.perf_counter() - 0.001,
    )
    assert result == []
    assert expired.last_search_stats["deadline_exhausted"] is True


class _LocalQdrant:
    """Minimal local Qdrant wrapper for bi-temporal store tests."""

    def __init__(self) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.client = QdrantClient(":memory:")
        self.dimension = 2
        self.collection_facts = "facts"
        self.collection_prefs = "prefs"
        self.client.create_collection(
            "facts", vectors_config=VectorParams(size=2, distance=Distance.COSINE)
        )

    def upsert(self, collection_name: str, id: str, vector, payload: dict) -> None:
        from qdrant_client.models import PointStruct

        values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        self.client.upsert(
            collection_name,
            points=[PointStruct(id=id, vector=values, payload=payload)],
        )

    def update(self, collection_name: str, id: str, payload: dict) -> bool:
        self.client.set_payload(collection_name, payload=payload, points=[id])
        return True

    def get(self, collection_name: str, point_id: str) -> dict | None:
        points = self.client.retrieve(collection_name, [point_id], with_payload=True)
        if not points:
            return None
        return {"id": str(points[0].id), "payload": points[0].payload}

    def search(self, collection_name: str, vector, limit: int, filters: dict | None = None):
        return []

    def scroll(self, collection_name: str, filters: dict | None = None, limit: int = 1000):
        results, _ = self.client.scroll(
            collection_name,
            scroll_filter=None,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        rows = [{"id": str(point.id), "payload": point.payload} for point in results]
        for key, value in (filters or {}).items():
            rows = [row for row in rows if (row.get("payload") or {}).get(key) == value]
        return rows[:limit]


def test_bitemporal_revision_preserves_historical_valid_time():
    from hippocampai.storage.bitemporal_store import BiTemporalStore

    store = BiTemporalStore(_LocalQdrant(), collection_name="facts")
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    change = datetime(2023, 6, 1, tzinfo=timezone.utc)
    from hippocampai.models.bitemporal import BiTemporalFact

    original = BiTemporalFact(
        text="Alice lives in NYC",
        user_id="alice",
        entity_id="alice",
        property_name="location",
        valid_from=start,
    )
    store.store_fact(original, [1.0, 0.0])
    revised = store.revise_fact(
        SimpleNamespace(
            original_fact_id=original.id,
            new_text="Alice lives in SF",
            reason="moved",
            confidence=0.95,
            new_valid_from=change,
            new_valid_to=None,
            metadata={},
        ),
        [0.0, 1.0],
        "alice",
    )
    old = store.get_fact_by_id(original.id)
    assert old is not None
    assert old.status == FactStatus.SUPERSEDED
    assert old.valid_to == change
    # Original remains queryable at its historical valid time, new value is
    # available after the change; later updates did not erase historical truth.
    history = store.get_fact_history(original.fact_id)
    assert {item.text for item in history} >= {"Alice lives in NYC", "Alice lives in SF"}
    assert old.is_valid_at(datetime(2023, 3, 1, tzinfo=timezone.utc)) is True
    assert old.is_valid_at(datetime(2023, 9, 1, tzinfo=timezone.utc)) is False
    assert revised.is_valid_at(datetime(2023, 9, 1, tzinfo=timezone.utc)) is True
