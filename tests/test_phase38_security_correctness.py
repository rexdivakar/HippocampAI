"""Phase 38 security/correctness/recovery regressions.

Covers bounded query-plan parsing (CodeQL #21/#22), configurable query/text
limits, tenant-filtered Qdrant child-span ANN search, scoped span-index
checkpoints, leases/fencing, durable outbox retries/dead-letters, deletion
verification/resurrection safety, hard-forget scrubbing, model signatures,
cross-entrypoint config parity, and backup/restore derived-state invalidation.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from hippocampai.consistency.store import MutationStore
from hippocampai.core.contracts import EngineSettings, RetrievalSettings, SpanIndexSettings
from hippocampai.deployment.metadata import (
    RestoreError,
    backup_metadata,
    migrate_metadata,
    restore_metadata,
)
from hippocampai.hierarchy import build_hierarchy_metadata
from hippocampai.hierarchy.span_index import (
    QdrantSpanVectorIndex,
    SpanVectorIndex,
    build_span_vector_index,
)
from hippocampai.hierarchy.span_index_state import (
    SpanIndexLeaseError,
    SpanIndexModelMismatch,
    SpanIndexStateConflict,
    SpanIndexStateStore,
)
from hippocampai.retrieval.query_plan import (
    analyze_query,
    query_within_limits,
    resolve_entity_aliases,
    temporal_match_score,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Query planner security + bounded parsing
# ---------------------------------------------------------------------------


def test_query_plan_handles_adversarial_lengths_unicode_and_nested_punctuation():
    adversarial = [
        "A" + "a" * 200_000 + "!",
        "A " * 20_000,
        " ".join("Alice" for _ in range(5000)) + "!",
        (" " * 20_000) + ("and then " * 5000),
        "What did Alice buy" + ("  " * 10_000) + "and" + ("  " * 10_000) + "where?",
        "a;b;c;" + (";and,while,whereas " * 5000),
        "ZX-9182-Alpha's " * 3000 + "???",
    ]
    start = time.perf_counter()
    for text in adversarial:
        plan = analyze_query(text, max_chars=512, max_tokens=32)
        assert len(plan.original) <= 512
        assert len(plan.original.split()) <= 32
        assert len(plan.subqueries) <= 4
        assert len(plan.entities) <= 16
    elapsed = time.perf_counter() - start
    assert elapsed < 1.5

    # Unicode / multilingual behaviour remains intact.
    unicode_query = "¿Dónde vive Alice Smith en São Paulo? 2023年5月; note — café"
    plan = analyze_query(unicode_query)
    assert plan.original == unicode_query
    assert "Alice Smith" in plan.entities
    assert analyze_query("Where does Alice live?", max_chars=10).original == "Where does"

    # Malformed / repetitive connectors cannot split into unbounded clauses.
    repeated = "Alice did this and what did Bob do? " * 1000
    plan = analyze_query(repeated)
    assert len(plan.subqueries) <= 4
    assert analyze_query(";".join(["Alice went to the harbor"] * 1000)).subqueries.__len__() <= 4

    # Source still has no nested-quantifier entity/conjunction regexes that
    # triggered CodeQL alerts #21/#22.
    import inspect

    from hippocampai.retrieval import query_plan

    source = inspect.getsource(query_plan)
    assert "_ENTITY_RE" not in source
    assert "_CONJUNCTION_SPLIT_RE" not in source


def test_query_token_and_character_budget_helpers():
    assert query_within_limits("hello world", max_chars=100, max_tokens=2)
    assert not query_within_limits("hello world", max_chars=100, max_tokens=1)
    assert not query_within_limits("hello world", max_chars=4, max_tokens=10)
    assert query_within_limits("one\u00a0two\u2003three", max_chars=100, max_tokens=3)
    assert not query_within_limits("one\u00a0two\u2003three", max_chars=100, max_tokens=2)
    plan = analyze_query(" ".join(f"word{i}" for i in range(500)), max_chars=4096, max_tokens=7)
    assert len(plan.original.split()) == 7


def test_alias_resolution_and_temporal_score_are_bounded():
    text = "Caroline Smith met Bob Jones. " * 1000
    start = time.perf_counter()
    aliases = resolve_entity_aliases(["Caroline", "Bob"], [text])
    assert aliases == {"Caroline": "Caroline Smith", "Bob": "Bob Jones"}
    assert time.perf_counter() - start < 0.5
    assert temporal_match_score(["May 2023", "yesterday"], "On May 2023 and yesterday") == 1.0


# ---------------------------------------------------------------------------
# Local in-memory Qdrant fixture (no external service required)
# ---------------------------------------------------------------------------


class _LocalQdrantStore:
    def __init__(self, dimension: int = 2) -> None:
        self.client = QdrantClient(":memory:")
        self.collection_facts = "facts"
        self.collection_prefs = "prefs"
        self.dimension = dimension
        self.hnsw_m = 16
        self.ef_construction = 32
        self.ef_search = 32
        self.indexing_threshold = 0
        for name in (self.collection_facts, self.collection_prefs):
            self.client.create_collection(
                name, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
            )

    def get(self, collection: str, point_id: str) -> dict[str, Any] | None:
        points = self.client.retrieve(collection, [point_id], with_payload=True)
        if not points:
            return None
        return {"id": str(points[0].id), "payload": points[0].payload}

    def get_many(self, collection: str, ids: list[str]) -> list[dict[str, Any]]:
        points = self.client.retrieve(collection, list(ids), with_payload=True)
        return [{"id": str(point.id), "payload": point.payload} for point in points]

    def scroll_all(
        self,
        collection_name: str,
        filters: dict[str, Any] | None = None,
        page_size: int = 256,
        max_points: int | None = None,
    ) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        offset = None
        while max_points is None or len(points) < max_points:
            batch, offset = self.client.scroll(
                collection_name,
                limit=page_size,
                offset=offset,
                with_payload=True,
            )
            points.extend({"id": str(point.id), "payload": point.payload} for point in batch)
            if offset is None or not batch:
                break
        return points

    def put(self, collection: str, memory_id: str, payload: dict[str, Any]) -> None:
        self.client.upsert(
            collection,
            points=[PointStruct(id=memory_id, vector=[0.1, 0.2], payload=payload)],
        )

    def delete_point(self, collection: str, memory_id: str) -> None:
        self.client.delete(
            collection, points_selector=PointIdsList(points=[memory_id])
        )


def _span_embed(piece: str) -> np.ndarray:
    lowered = piece.casefold()
    if "lighthouse" in lowered or "harbor" in lowered:
        return np.array([1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 1.0], dtype=np.float32)


def _span_embed_many(pieces: list[str]) -> list[np.ndarray]:
    return [_span_embed(piece) for piece in pieces]


def _payload(memory_id: str, text: str, user_id: str = "alice") -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    hierarchy = build_hierarchy_metadata(memory_id, text, user_id, "s1")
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
        "hierarchy": hierarchy,
    }


def _emit_event(
    store: MutationStore,
    memory_id: str,
    *,
    user_id: str = "alice",
    collection: str = "facts",
    deleted: bool = False,
    update: bool = False,
) -> None:
    operation = "delete" if deleted else ("update" if update else "create")
    record, _ = store.begin_operation(
        user_id=user_id,
        memory_id=memory_id,
        operation=operation,
        payload={"collection": collection},
        claim_owner="test-worker",
        lease_seconds=60.0,
    )
    store.complete_operation(
        record.operation_id,
        result={"id": memory_id},
        mark_version={
            "memory_id": memory_id,
            "user_id": user_id,
            "collection": collection,
            "create": not update and not deleted,
            "deleted": deleted,
        },
        fencing_token=record.fencing_token,
        owner="test-worker",
    )


# ---------------------------------------------------------------------------
# Qdrant child-span ANN index: tenant isolation, model signatures, offsets
# ---------------------------------------------------------------------------


def test_qdrant_span_index_ann_search_tenant_isolation_multi_span_and_deletes(tmp_path):
    qdrant = _LocalQdrantStore()
    state = SpanIndexStateStore(str(tmp_path / "span_state.db"))
    index = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="embed-v1",
        span_collection="facts__spans",
        state_store=state,
    )
    memory_id = str(uuid4())
    text = "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            "alice: the lighthouse launch code North-Star-42 is for the harbor.",
            "bob: harbor ferry schedule changed on Monday.",
        ]
    )
    hierarchy = build_hierarchy_metadata(memory_id, text, "alice", "s9")
    qdrant.put("facts", memory_id, _payload(memory_id, text))

    assert index.upsert_memory_spans("alice", "facts", memory_id, text, hierarchy, _span_embed) == 3
    hits = index.search("alice", "facts", [1.0, 0.0], top_k=5)
    assert len(hits) == 3
    assert all(hit.memory_id == memory_id for hit in hits)
    top = hits[0]
    assert top.span_index == 1
    piece = text[top.char_start : top.char_end]
    assert top.text_sha256 == hashlib.sha256(piece.encode()).hexdigest()
    assert "lighthouse" in piece

    parents = index.search_parent_spans(
        "alice", "facts", [1.0, 0.0], top_k_parents=3, max_spans_per_parent=2
    )
    assert len(parents) == 1 and len(parents[0]["spans"]) == 2
    assert parents[0]["spans"][0]["offset_unit"] == "character"

    # Cross-tenant isolation and per-tenant delete.
    assert index.search("bob", "facts", [1.0, 0.0]) == []
    bob_id = str(uuid4())
    bob_text = "\n".join(["bob: first line.", "bob: lighthouse second line."])
    bob_h = build_hierarchy_metadata(bob_id, bob_text, "bob", "s2")
    qdrant.put("facts", bob_id, _payload(bob_id, bob_text, "bob"))
    index.upsert_memory_spans("bob", "facts", bob_id, bob_text, bob_h, _span_embed)
    assert len(index.search("bob", "facts", [1.0, 0.0])) == 2
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 3

    # Delete memory verifies child-span removal and parent inactivity.
    qdrant.delete_point("facts", memory_id)
    removed = index.delete_memory("alice", memory_id, "facts")
    assert removed == 3
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    verification = state.get_deletion_verification("alice", "facts", memory_id)
    assert verification is not None and verification["verified"] is True
    assert state.is_deletion_verified("alice", "facts", memory_id)
    # Bob's spans are untouched.
    assert len(index.search("bob", "facts", [1.0, 0.0])) == 2

    # Model signature change purges old-model vectors and never returns stale hits.
    new_model = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="embed-v2",
        span_collection="facts__spans",
        state_store=state,
    )
    assert new_model.search("bob", "facts", [1.0, 0.0]) == []  # stale scope rejected
    new_model.upsert_memory_spans("bob", "facts", bob_id, bob_text, bob_h, _span_embed)
    new_state = state.get_scope_state("bob", "facts", backend="qdrant")
    assert new_state is not None and new_state["model_id"] == "embed-v2"
    assert len(new_model.search("bob", "facts", [1.0, 0.0])) == 2
    assert new_model.last_sync["signature_resets"] >= 1

    # Dimension mismatches are rejected against an existing collection schema;
    # a fresh collection rejects wrong-dimension vectors and records outbox.
    with pytest.raises(SpanIndexModelMismatch):
        QdrantSpanVectorIndex(
            qdrant,
            dimension=3,
            model_id="embed-v2",
            span_collection="facts__spans",
            state_store=state,
        )
    mismatch = QdrantSpanVectorIndex(
        qdrant,
        dimension=3,
        model_id="embed-v2",
        span_collection="facts__spans_d3",
        state_store=state,
    )
    wrong = np.array([1.0, 0.0], dtype=np.float32)
    with pytest.raises(SpanIndexModelMismatch):
        mismatch.upsert_memory_spans(
            "alice", "facts", memory_id, text, hierarchy, lambda _piece: wrong
        )
    assert state.outbox_counts()["pending"] >= 1
    assert mismatch.search("alice", "facts", [1.0, 0.0, 0.0]) == []
    index.close()
    new_model.close()
    mismatch.close()
    state.close()


def test_span_index_state_leases_fencing_cas_outbox_dead_letter(tmp_path):
    state = SpanIndexStateStore(str(tmp_path / "state.db"))
    state.ensure_scope_signature(
        "alice",
        "facts",
        backend="qdrant",
        span_collection="facts__spans",
        model_id="m1",
        dimension=2,
    )
    token = state.acquire_scope_lease("alice", "facts", "worker-a", backend="qdrant")
    assert token == 1
    with pytest.raises(SpanIndexLeaseError):
        state.acquire_scope_lease("alice", "facts", "worker-b", backend="qdrant")

    applied = state.apply_checkpoint(
        "alice",
        "facts",
        expected_previous_version=0,
        new_version=1,
        initialized=True,
        owner="worker-a",
        fencing_token=token,
        backend="qdrant",
    )
    assert applied["applied_version"] == 1 and applied["initialized"] is True
    # Old/stale fencing token cannot advance a checkpoint.
    state.acquire_scope_lease("alice", "facts", "worker-b", backend="qdrant")
    with pytest.raises(SpanIndexStateConflict):
        state.apply_checkpoint(
            "alice",
            "facts",
            expected_previous_version=1,
            new_version=2,
            owner="worker-a",
            fencing_token=token,
            backend="qdrant",
        )
    # CAS conflict when expected previous version is stale.
    token_b = state.get_scope_state("alice", "facts", backend="qdrant")["fencing_token"]
    with pytest.raises(SpanIndexStateConflict):
        state.apply_checkpoint(
            "alice",
            "facts",
            expected_previous_version=0,
            new_version=2,
            owner="worker-b",
            fencing_token=token_b,
            backend="qdrant",
        )
    state.apply_checkpoint(
        "alice",
        "facts",
        expected_previous_version=1,
        new_version=2,
        owner="worker-b",
        fencing_token=token_b,
        backend="qdrant",
    )
    assert state.get_scope_state("alice", "facts", backend="qdrant")["applied_version"] == 2

    # Outbox leases, fencing, retries and dead-letter behaviour.
    op_id = state.enqueue_outbox("alice", "facts", "mem-1", "upsert", max_attempts=2)
    claimed = state.claim_outbox("worker-1", limit=5, lease_seconds=30)
    assert len(claimed) == 1 and claimed[0]["fencing_token"] == 1
    assert state.claim_outbox("worker-2", limit=5) == []  # same memory blocked
    assert state.complete_outbox(op_id, owner="worker-1", fencing_token=99) is False
    assert state.fail_outbox(op_id, "transient", owner="worker-1", fencing_token=1) == "pending"
    claimed_again = state.claim_outbox("worker-2", limit=5)
    assert len(claimed_again) == 1 and claimed_again[0]["fencing_token"] == 2
    assert (
        state.fail_outbox(
            op_id, "permanent", owner="worker-2", fencing_token=2, retry=True
        )
        == "failed"
    )
    dead = state.list_outbox(status="failed")
    assert len(dead) == 1 and dead[0]["attempts"] == 2
    assert state.outbox_counts()["failed"] == 1
    assert state.retry_outbox("alice") == 1
    claimed_third = state.claim_outbox("worker-3", limit=5)
    assert len(claimed_third) == 1
    assert state.complete_outbox(op_id, owner="worker-3", fencing_token=3) is True
    assert state.outbox_counts()["completed"] == 1

    # Newer intent supersedes old pending work.
    old = state.enqueue_outbox("alice", "facts", "mem-2", "upsert")
    new = state.enqueue_outbox("alice", "facts", "mem-2", "delete")
    assert old != new
    statuses = {
        row["operation_id"]: row["status"]
        for row in state.list_outbox(user_id="alice", limit=50)
    }
    assert statuses[old] == "superseded" and statuses[new] == "pending"

    # Lease expiry permits takeover; old token still rejected.
    state.acquire_scope_lease(
        "alice", "facts", "worker-c", backend="qdrant", lease_seconds=0.001
    )
    token_c = state.get_scope_state("alice", "facts", backend="qdrant")["fencing_token"]
    time.sleep(0.01)
    token_d = state.acquire_scope_lease("alice", "facts", "worker-d", backend="qdrant")
    assert token_d > token_c
    with pytest.raises(SpanIndexStateConflict):
        state.apply_checkpoint(
            "alice",
            "facts",
            expected_previous_version=2,
            new_version=3,
            owner="worker-c",
            fencing_token=token_c,
            backend="qdrant",
        )
    state.close()


def test_span_index_sync_bootstrap_incremental_failure_retry_and_deletion(tmp_path):
    qdrant = _LocalQdrantStore()
    state = SpanIndexStateStore(str(tmp_path / "state.db"))
    mutations = MutationStore(str(tmp_path / "mutations.db"))
    index = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="m1",
        span_collection="facts__spans",
        state_store=state,
    )
    memory_id = str(uuid4())
    text = "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            "alice: the lighthouse launch code North-Star-42 is for the harbor.",
            "bob: harbor ferry schedule changed on Monday.",
        ]
    )
    qdrant.put("facts", memory_id, _payload(memory_id, text))
    _emit_event(mutations, memory_id)

    bootstrap = index.sync_scope("alice", "facts", mutations, _span_embed_many)
    assert bootstrap["rebuilt"] is True and bootstrap["initialized"] is True
    assert bootstrap["applied_version"] == 1
    status = index.indexing_status("alice", "facts", durable=mutations)
    assert status["ready"] is True and status["write_version_lag"] == 0
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 3

    # Incremental update through durable change log.
    text_v2 = "\n".join(
        ["alice: garden notes.", "alice: fresh lighthouse harbor clue."]
    )
    qdrant.put("facts", memory_id, _payload(memory_id, text_v2))
    _emit_event(mutations, memory_id, update=True)
    update_result = index.sync_scope("alice", "facts", mutations, _span_embed_many)
    assert update_result["changed"] is True and update_result["applied_version"] == 2
    hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(hits) == 2
    assert all(0 <= hit.char_end <= len(text_v2) for hit in hits)

    # Failing embedder leaves checkpoint behind + visible retryable outbox.
    text_v3 = "\n".join(["alice: one note.", "alice: lighthouse new note."])
    qdrant.put("facts", memory_id, _payload(memory_id, text_v3))
    _emit_event(mutations, memory_id, update=True)

    def failing_embed(_pieces: list[str]) -> list[np.ndarray]:
        raise RuntimeError("embedding model unavailable")

    failed = index.sync_scope("alice", "facts", mutations, failing_embed)
    assert failed.get("incomplete") == "apply_failed"
    assert failed["applied_version"] == 2
    degraded = index.indexing_status("alice", "facts", durable=mutations)
    assert degraded["ready"] is False
    assert degraded["write_version_lag"] == 1
    assert degraded["pending"] == 1
    index.retry_failed_outbox("alice")
    reconciled = index.reconcile_outbox(_span_embed_many, owner="reconcile-worker")
    assert reconciled["checked"] == 1 and reconciled["completed"] == 1
    assert state.outbox_counts()["pending"] == 0
    # Span data is repaired, but the checkpoint only advances via contiguous
    # event sync (never marked current while indexing failed).
    assert index.indexing_status("alice", "facts", durable=mutations)["ready"] is False
    repaired = index.sync_scope("alice", "facts", mutations, _span_embed_many)
    assert repaired["applied_version"] == 3
    assert index.indexing_status("alice", "facts", durable=mutations)["ready"] is True
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 2

    # Unrecoverable retries become dead-letter rows and stay visible.
    qdrant.put("facts", memory_id, _payload(memory_id, text))
    _emit_event(mutations, memory_id, update=True)
    index.sync_scope("alice", "facts", mutations, failing_embed)
    state.retry_outbox()  # no-op on pending; ensures attempts start at existing
    for attempt in range(10):
        rows = state.claim_outbox(f"worker-{attempt}", limit=5)
        if not rows:
            break
        state.fail_outbox(
            rows[0]["operation_id"],
            "still failing",
            owner=f"worker-{attempt}",
            fencing_token=rows[0]["fencing_token"],
        )
    dead = state.list_outbox(status="failed", user_id="alice")
    assert dead and dead[0]["last_error"] == "still failing"
    state.retry_outbox("alice")
    reconciled = index.reconcile_outbox(_span_embed_many, owner="reconcile-worker-2")
    assert reconciled["completed"] == 1
    index.sync_scope("alice", "facts", mutations, _span_embed_many)

    # Delete event removes spans and records verified deletion.
    qdrant.delete_point("facts", memory_id)
    _emit_event(mutations, memory_id, deleted=True)
    delete_result = index.sync_scope("alice", "facts", mutations, _span_embed_many)
    assert delete_result["applied_version"] == 5
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    assert state.is_deletion_verified("alice", "facts", memory_id)
    assert index.indexing_status("alice", "facts", durable=mutations)["ready"] is True

    # Tombstoned parent + stale outbox upsert must not resurrect spans.
    memory_id_2 = str(uuid4())
    text_2 = "\n".join(["alice: line one.", "alice: line two harbor lighthouse."])
    payload_2 = _payload(memory_id_2, text_2)
    qdrant.put("facts", memory_id_2, payload_2)
    index.upsert_memory_spans("alice", "facts", memory_id_2, text_2, payload_2["hierarchy"], _span_embed)
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 2
    mutations.add_tombstone(memory_id_2, "alice", reason="hard_forgotten")
    state.enqueue_outbox("alice", "facts", memory_id_2, "upsert")
    res = index.reconcile_outbox(_span_embed_many, tombstones=mutations)
    assert res["checked"] == 1 and res["deleted"] == 1
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    assert state.is_deletion_verified("alice", "facts", memory_id_2)

    # Hard-forget scrubs all outbox rows; tenant delete keeps other tenants.
    bob_id = str(uuid4())
    bob_text = "\n".join(["bob: first line.", "bob: lighthouse second line."])
    bob_payload = _payload(bob_id, bob_text, "bob")
    qdrant.put("facts", bob_id, bob_payload)
    index.upsert_memory_spans("bob", "facts", bob_id, bob_text, bob_payload["hierarchy"], _span_embed)
    for action in ("upsert", "delete"):
        state.enqueue_outbox("alice", "facts", "scrub-target", action)
    scrub_removed = state.scrub_memory("alice", "scrub-target")
    assert scrub_removed["outbox_scrubbed"] >= 2
    assert state.list_outbox(user_id="alice", collection="facts") == [] or all(
        row["memory_id"] != "scrub-target"
        for row in state.list_outbox(user_id="alice", collection="facts")
    )
    index.delete_user("alice")
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    assert len(index.search("bob", "facts", [1.0, 0.0])) == 2
    assert state.get_scope_state("bob", "facts", backend="qdrant") is not None
    assert state.get_scope_state("alice", "facts", backend="qdrant") is None
    index.close()
    state.close()


# ---------------------------------------------------------------------------
# Config parity + backup/restore derived-state invalidation
# ---------------------------------------------------------------------------


def test_span_index_settings_and_builder_parity_across_contracts(tmp_path):
    base_config = SimpleNamespace(
        enable_span_vectors=False,
        span_vector_backend="qdrant",
        span_vector_db_path=None,
        span_vector_state_db_path=None,
        span_vector_collection=None,
        span_vector_model_id=None,
        span_vector_min_span_chars=1,
        embed_dimension=2,
        embed_model="test-embed",
        sqlite_path=str(tmp_path / "auth.db"),
        lexical_db_path=str(tmp_path / "lexical.db"),
        collection_facts="facts",
        collection_prefs="prefs",
        query_max_chars=2048,
        query_max_tokens=128,
        rerank_gating=True,
        rerank_exact_bypass=True,
        rerank_deadline_ms=150.0,
        rerank_queue_timeout_ms=50.0,
        rerank_max_pair_tokens=64,
        max_memory_text_chars=1234,
    )
    retrieval = RetrievalSettings.from_config(base_config)
    assert retrieval.query_max_chars == 2048 and retrieval.query_max_tokens == 128
    assert retrieval.retriever_kwargs()["query_max_chars"] == 2048
    settings = EngineSettings.from_config(base_config)
    assert isinstance(settings.span_index, SpanIndexSettings)
    assert settings.span_index.enabled is False
    assert settings.service_kwargs()["query_max_tokens"] == 128
    assert settings.service_kwargs()["max_memory_text_chars"] == 1234
    assert settings.span_index.to_dict()["backend"] == "qdrant"

    qdrant = _LocalQdrantStore()
    embedder = SimpleNamespace(dimension=2, model_name="test-embed")
    assert build_span_vector_index(base_config, qdrant, embedder) is None

    sqlite_config = SimpleNamespace(
        **{
            **vars(base_config),
            "enable_span_vectors": True,
            "span_vector_backend": "sqlite",
            "span_vector_db_path": str(tmp_path / "legacy_spans.db"),
        }
    )
    legacy = build_span_vector_index(sqlite_config, qdrant, embedder)
    assert isinstance(legacy, SpanVectorIndex)
    legacy.close()

    qdrant_config = SimpleNamespace(
        **{
            **vars(base_config),
            "enable_span_vectors": True,
            "span_vector_backend": "qdrant",
            "span_vector_model_id": "test-embed",
            "span_vector_state_db_path": str(tmp_path / "span_state.db"),
        }
    )
    modern = build_span_vector_index(qdrant_config, qdrant, embedder)
    assert isinstance(modern, QdrantSpanVectorIndex)
    assert modern.dimension == 2 and modern.model_id == "test-embed"
    assert modern.backend == "qdrant"
    modern.close()


def test_backup_restore_includes_derived_state_and_invalidates_stale_checkpoints(tmp_path):
    auth_path = tmp_path / "auth.db"
    migration_config = SimpleNamespace(
        deployment_profile="auto",
        db_type="sqlite",
        sqlite_path=str(auth_path),
        jobs_sqlite_path=str(tmp_path / "jobs.db"),
        cache_backend="local",
        jobs_backend="sqlite",
        postgres_password="strong-password",
    )
    migrate_metadata(migration_config)

    # Create a durable span-state DB with checkpoint/outbox/verification rows.
    span_state_path = tmp_path / "span_state.db"
    state = SpanIndexStateStore(str(span_state_path))
    state.ensure_scope_signature(
        "alice",
        "facts",
        backend="qdrant",
        span_collection="facts__spans",
        model_id="m1",
        dimension=2,
    )
    token = state.acquire_scope_lease("alice", "facts", "worker", backend="qdrant")
    state.apply_checkpoint(
        "alice",
        "facts",
        expected_previous_version=0,
        new_version=5,
        owner="worker",
        fencing_token=token,
        backend="qdrant",
    )
    state.record_deletion_verification(
        "alice", "facts", "deleted-id", spans_deleted=True, parent_inactive=True
    )
    state.enqueue_outbox("alice", "facts", "pending-id", "upsert")
    state.close()

    # Create a lexical SQLite DB with a synced checkpoint.
    from hippocampai.retrieval.lexical_store import PersistentLexicalStore

    lexical_path = tmp_path / "lexical.db"
    lexical = PersistentLexicalStore(str(lexical_path))
    lexical.replace_all_corpora(
        "alice",
        {"facts": [("doc-1", "Alice note", {"id": "doc-1"})]},
        applied_version=4,
    )
    assert lexical.get_sync_state("alice") == {"applied_version": 4, "initialized": True}
    lexical.close()

    backup_dir = tmp_path / "backup"
    manifest = backup_metadata(
        auth_path,
        None,
        backup_dir,
        extra_sqlite={"span_state": str(span_state_path), "lexical": str(lexical_path)},
    )
    kinds = {entry["kind"] for entry in manifest["files"]}
    assert kinds == {"auth", "span_state", "lexical"}
    assert (backup_dir / "span_state.db").exists()
    assert (backup_dir / "lexical.db").exists()

    # Manifest containing span_state requires a restore target mapping.
    with pytest.raises(RestoreError, match="extra_sqlite"):
        restore_metadata(backup_dir, auth_path, None, force=True)

    result = restore_metadata(
        backup_dir,
        auth_path,
        None,
        force=True,
        extra_sqlite={"span_state": str(span_state_path), "lexical": str(lexical_path)},
    )
    assert {entry["kind"] for entry in result["restored"]} == {
        "auth",
        "span_state",
        "lexical",
    }
    invalidation = result["derived_state_invalidated"]
    assert invalidation["span_scopes_invalidated"] == 1
    assert invalidation["span_outbox_cleared"] == 1
    assert invalidation["span_verifications_cleared"] == 1
    assert invalidation["lexical_scopes_reset"] == 1

    restored_state = SpanIndexStateStore(str(span_state_path))
    scope = restored_state.get_scope_state("alice", "facts", backend="qdrant")
    assert scope is not None
    assert scope["applied_version"] == 0 and scope["initialized"] is False
    assert restored_state.list_outbox() == []
    assert restored_state.get_deletion_verification("alice", "facts", "deleted-id") is None
    restored_state.close()
    restored_lexical = PersistentLexicalStore(str(lexical_path))
    assert restored_lexical.get_sync_state("alice") == {
        "applied_version": 0,
        "initialized": False,
    }
    restored_lexical.close()

    # Restoring an auth-only backup still invalidates an existing newer
    # derived span-state DB supplied in extra_sqlite.
    auth_only_dir = tmp_path / "auth_only_backup"
    backup_metadata(auth_path, None, auth_only_dir)
    state = SpanIndexStateStore(str(span_state_path))
    state.ensure_scope_signature(
        "alice", "facts", backend="qdrant", span_collection="facts__spans", model_id="m1", dimension=2
    )
    token = state.acquire_scope_lease("alice", "facts", "worker2", backend="qdrant")
    state.apply_checkpoint(
        "alice",
        "facts",
        expected_previous_version=0,
        new_version=9,
        owner="worker2",
        fencing_token=token,
        backend="qdrant",
    )
    state.enqueue_outbox("alice", "facts", "resurrection-id", "upsert")
    state.close()
    auth_restore = restore_metadata(
        auth_only_dir,
        auth_path,
        None,
        force=True,
        extra_sqlite={"span_state": str(span_state_path)},
    )
    assert auth_restore["derived_state_invalidated"]["span_scopes_invalidated"] == 1
    state = SpanIndexStateStore(str(span_state_path))
    scope = state.get_scope_state("alice", "facts", backend="qdrant")
    assert scope is not None and scope["initialized"] is False and scope["applied_version"] == 0
    assert state.list_outbox() == []
    state.close()


def test_postgres_batch_methods_exist_and_declare_support():
    from hippocampai.consistency.postgres_store import PostgresMutationStore

    assert PostgresMutationStore.batch_mutations_supported is True
    assert callable(PostgresMutationStore.begin_create_operations_batch)
    assert callable(PostgresMutationStore.complete_operations_batch)
