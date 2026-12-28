"""PostgreSQL shared span-generation coordination across two instances."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from hippocampai.hierarchy import build_hierarchy_metadata
from hippocampai.hierarchy.span_index import QdrantSpanVectorIndex
from hippocampai.hierarchy.span_index_postgres import (
    CoordinatedSpanIndexStateStore,
    PostgresSpanCoordination,
)
from hippocampai.hierarchy.span_index_state import SpanIndexLeaseError, SpanIndexStateConflict

pytestmark = pytest.mark.integration


def _pg_config() -> SimpleNamespace | None:
    host = os.getenv("POSTGRES_TEST_HOST") or os.getenv("POSTGRES_HOST")
    if not host or host not in {"127.0.0.1", "localhost"}:
        return None
    return SimpleNamespace(
        db_type="postgres",
        postgres_host=host,
        postgres_port=int(
            os.getenv("POSTGRES_TEST_PORT") or os.getenv("POSTGRES_PORT") or 5432
        ),
        postgres_db=os.getenv("POSTGRES_TEST_DB")
        or os.getenv("POSTGRES_DB")
        or "hippocampai",
        postgres_user=os.getenv("POSTGRES_TEST_USER")
        or os.getenv("POSTGRES_USER")
        or "hippocampai",
        postgres_password=os.getenv("POSTGRES_TEST_PASSWORD")
        or os.getenv("POSTGRES_PASSWORD")
        or "",
    )


class _SharedLocalQdrant:
    def __init__(self) -> None:
        self.client = QdrantClient(":memory:")
        self.collection_facts = "facts"
        self.collection_prefs = "prefs"
        self.dimension = 2
        self.hnsw_m = 16
        self.ef_construction = 32
        self.ef_search = 32
        self.indexing_threshold = 0
        for name in (self.collection_facts, self.collection_prefs):
            self.client.create_collection(
                name,
                vectors_config=VectorParams(size=2, distance=Distance.COSINE),
            )

    def get(self, collection: str, point_id: str) -> dict[str, Any] | None:
        points = self.client.retrieve(collection, [point_id], with_payload=True)
        if not points:
            return None
        return {"id": str(points[0].id), "payload": points[0].payload}

    def get_many(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        points = self.client.retrieve(collection, list(ids), with_payload=True)
        return [{"id": str(point.id), "payload": point.payload} for point in points]

    def put(self, collection: str, memory_id: str, payload: dict[str, Any]) -> None:
        self.client.upsert(
            collection,
            points=[PointStruct(id=memory_id, vector=[0.1, 0.2], payload=payload)],
        )


def _embed_many(pieces: list[str]) -> list[np.ndarray]:
    return [np.array([1.0, 0.0], dtype=np.float32) for _ in pieces]


def _payload(memory_id: str, text: str, user_id: str) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": memory_id,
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
        "hierarchy": build_hierarchy_metadata(memory_id, text, user_id, "s1"),
    }


def test_postgres_shared_coordination_prevents_conflicting_generations(tmp_path):
    config = _pg_config()
    if config is None:
        pytest.skip("POSTGRES_TEST_HOST/POSTGRES_HOST not configured")
    pytest.importorskip("psycopg2")
    token = uuid.uuid4().hex[:10]
    user = f"phase46-span-{token}"
    collection = "facts"
    span_collection = f"phase46_spans_{token}"

    coord_a = PostgresSpanCoordination(config)
    coord_b = PostgresSpanCoordination(config)
    state_a = CoordinatedSpanIndexStateStore(str(tmp_path / "a.db"), coord_a)
    state_b = CoordinatedSpanIndexStateStore(str(tmp_path / "b.db"), coord_b)
    try:
        for store in (state_a, state_b):
            store.ensure_scope_signature(
                user,
                collection,
                span_collection=span_collection,
                model_id="m1",
                dimension=2,
                schema_version=2,
            )
        token_a = state_a.acquire_scope_lease(
            user, collection, "instance-a", lease_seconds=30.0
        )
        # A second application instance cannot acquire the same shared lease.
        with pytest.raises(SpanIndexLeaseError):
            state_b.acquire_scope_lease(
                user, collection, "instance-b", lease_seconds=30.0
            )
        gen_a = state_a.begin_rebuild_generation(
            user,
            collection,
            owner="instance-a",
            fencing_token=token_a,
        )
        assert gen_a == 1
        published_a = state_a.publish_rebuild_generation(
            user,
            collection,
            owner="instance-a",
            fencing_token=token_a,
            generation=gen_a,
            applied_version=4,
        )
        assert published_a["published_generation"] == 1
        # Instance B observes the shared publication immediately through its
        # own local state store.
        observed_b = state_b.get_scope_state(user, collection)
        assert observed_b is not None
        assert observed_b["published_generation"] == 1
        assert observed_b["applied_version"] == 4
        assert observed_b["initialized"] is True

        # Instance A publishes next generation; instance B observes it.
        token_a2 = state_a.acquire_scope_lease(
            user, collection, "instance-a", lease_seconds=30.0
        )
        gen_a2 = state_a.begin_rebuild_generation(
            user, collection, owner="instance-a", fencing_token=token_a2
        )
        state_a.publish_rebuild_generation(
            user,
            collection,
            owner="instance-a",
            fencing_token=token_a2,
            generation=gen_a2,
            applied_version=5,
        )
        assert state_b.get_scope_state(user, collection)["published_generation"] == 2

        # Instance B takes the lease; stale A can no longer publish or advance
        # the shared checkpoint, even if it still holds its old process state.
        token_b = state_b.acquire_scope_lease(
            user, collection, "instance-b", lease_seconds=30.0
        )
        gen_b = state_b.begin_rebuild_generation(
            user, collection, owner="instance-b", fencing_token=token_b
        )
        assert gen_b == 3
        with pytest.raises(SpanIndexStateConflict):
            state_a.publish_rebuild_generation(
                user,
                collection,
                owner="instance-a",
                fencing_token=token_a2,
                generation=gen_a2 + 1,
                applied_version=6,
            )
        with pytest.raises(SpanIndexStateConflict):
            state_a.apply_checkpoint(
                user,
                collection,
                expected_previous_version=5,
                new_version=6,
                owner="instance-a",
                fencing_token=token_a2,
            )
        published_b = state_b.publish_rebuild_generation(
            user,
            collection,
            owner="instance-b",
            fencing_token=token_b,
            generation=gen_b,
            applied_version=6,
        )
        assert published_b["published_generation"] == 3
        assert state_a.get_scope_state(user, collection)["published_generation"] == 3
        assert state_a.get_scope_state(user, collection)["applied_version"] == 6
    finally:
        state_a.close()
        state_b.close()
        coord_a.close()
        coord_b.close()


def test_two_instances_share_span_collection_generation_visibility(tmp_path):
    config = _pg_config()
    if config is None:
        pytest.skip("POSTGRES_TEST_HOST/POSTGRES_HOST not configured")
    pytest.importorskip("psycopg2")
    token = uuid.uuid4().hex[:10]
    user = f"phase46-vis-{token}"
    qdrant = _SharedLocalQdrant()
    span_collection = f"phase46_shared_spans_{token}"
    coord_a = PostgresSpanCoordination(config)
    coord_b = PostgresSpanCoordination(config)
    state_a = CoordinatedSpanIndexStateStore(str(tmp_path / "a.db"), coord_a)
    state_b = CoordinatedSpanIndexStateStore(str(tmp_path / "b.db"), coord_b)
    index_a = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="m1",
        span_collection=span_collection,
        state_store=state_a,
    )
    index_b = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="m1",
        span_collection=span_collection,
        state_store=state_b,
    )
    try:
        memory_id = str(uuid.uuid4())
        text = "alice: garden note.\nalice: lighthouse harbor code is North-Star."
        qdrant.put("facts", memory_id, _payload(memory_id, text, user))
        rebuilt = index_a.rebuild_scope(user, "facts", _embed_many, applied_version=1)
        assert rebuilt["initialized"] is True
        # Instance B sees the generation published by A and can search the
        # shared Qdrant collection without local rebuild/sync.
        hits_b = index_b.search(user, "facts", [1.0, 0.0])
        assert len(hits_b) == 2
        assert all(hit.index_generation == rebuilt["generation"] for hit in hits_b)
        assert index_b.search(user, "facts", [1.0, 0.0]) == hits_b
    finally:
        index_a.close()
        index_b.close()
        coord_a.close()
        coord_b.close()
