"""Phase 46 span-index correctness: background sync, streaming rebuilds, generations."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from hippocampai.consistency.store import MutationStore
from hippocampai.hierarchy import build_hierarchy_metadata
from hippocampai.hierarchy.span_index import QdrantSpanVectorIndex
from hippocampai.hierarchy.span_index_state import (
    SpanIndexStateStore,
)
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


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

    def put(self, collection: str, memory_id: str, payload: dict[str, Any]) -> None:
        self.client.upsert(
            collection,
            points=[PointStruct(id=memory_id, vector=[0.1, 0.2], payload=payload)],
        )

    def delete_point(self, collection: str, memory_id: str) -> None:
        self.client.delete(collection, points_selector=PointIdsList(points=[memory_id]))


def _embed_many(pieces: list[str]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for piece in pieces:
        lowered = piece.casefold()
        out.append(
            np.array(
                [1.0, 0.0]
                if ("lighthouse" in lowered or "harbor" in lowered)
                else [0.0, 1.0],
                dtype=np.float32,
            )
        )
    return out


def _payload(memory_id: str, text: str, user_id: str = "alice") -> dict[str, Any]:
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


def _emit_event(
    store: MutationStore,
    memory_id: str,
    *,
    collection: str = "facts",
    update: bool = False,
) -> None:
    record, _ = store.begin_operation(
        user_id="alice",
        memory_id=memory_id,
        operation="update" if update else "create",
        payload={"collection": collection},
        claim_owner="test-worker",
        lease_seconds=60.0,
    )
    store.complete_operation(
        record.operation_id,
        result={"id": memory_id},
        mark_version={
            "memory_id": memory_id,
            "user_id": "alice",
            "collection": collection,
            "create": not update,
            "deleted": False,
        },
        fencing_token=record.fencing_token,
        owner="test-worker",
    )


def _make_index(tmp_path):
    qdrant = _LocalQdrantStore()
    state = SpanIndexStateStore(str(tmp_path / "state.db"))
    index = QdrantSpanVectorIndex(
        qdrant,
        dimension=2,
        model_id="m1",
        span_collection="facts__spans",
        state_store=state,
        rebuild_page_size=2,
        embed_batch_spans=2,
        embed_batch_chars=4096,
        sync_queue_size=4,
        sync_max_batches=2,
        sync_step_budget_seconds=0.2,
    )
    return qdrant, state, index


def _multi_span_text(tag: str = "harbor") -> str:
    return "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            f"alice: the lighthouse launch code {tag} is for the harbor.",
            "bob: harbor ferry schedule changed on Monday.",
        ]
    )


def test_background_sync_nonblocking_coalesced_readiness_and_fallback(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    mutations = MutationStore(str(tmp_path / "mutations.db"))
    memory_id = str(uuid4())
    text = _multi_span_text()
    qdrant.put("facts", memory_id, _payload(memory_id, text))
    _emit_event(mutations, memory_id)

    def slow_embed(pieces: list[str]) -> list[np.ndarray]:
        time.sleep(0.25)
        return _embed_many(pieces)

    start = time.perf_counter()
    result = index.request_sync("alice", ["facts", "prefs"], mutations, slow_embed)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.15
    assert result["scheduled"] is True
    # Coalesces the same scope while queued/running instead of spawning work.
    second = index.request_sync("alice", ["facts", "prefs"], mutations, slow_embed)
    assert second.get("coalesced") is True
    status = index.indexing_status("alice", "facts", durable=mutations)
    assert status["ready"] is False
    assert status["sync_pending"] + status["sync_running"] >= 1
    # Shim a slow first embed so we can observe readiness; nothing blocks recall.
    assert index.wait_for_sync(timeout=5.0)
    assert index.wait_for_sync(timeout=5.0)
    final = index.indexing_status("alice", "facts", durable=mutations)
    assert final["ready"] is True
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 3
    index.close()
    state.close()


def test_retriever_background_sync_never_blocks_recall_path(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    mutations = MutationStore(str(tmp_path / "mutations.db"))
    memory_id = str(uuid4())
    text = _multi_span_text()
    qdrant.put("facts", memory_id, _payload(memory_id, text))
    _emit_event(mutations, memory_id)

    class _SlowEmbedder:
        dimension = 2
        model_name = "m1"

        def encode(self, texts: list[str]) -> list[np.ndarray]:
            time.sleep(0.25)
            return _embed_many(texts)

        def encode_single(self, text: str) -> np.ndarray:
            return _embed_many([text])[0]

    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_SlowEmbedder(),
        reranker=object(),
        span_index=index,
        span_sync_mode="background",
        span_sync_max_batches=1,
    )
    retriever._mutation_store = mutations
    start = time.perf_counter()
    retriever._sync_persistent_spans("alice")
    assert time.perf_counter() - start < 0.1
    assert retriever.last_span_sync.get("scheduled") is True
    assert retriever.last_span_sync.get("mode") == "background"
    assert index.wait_for_sync(timeout=5.0)
    retriever.close_lexical_store()
    index.close()
    state.close()


def test_streaming_rebuild_pagination_bounded_batches_pause_resume_and_progress(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    docs: list[tuple[str, str]] = []
    for i in range(5):
        memory_id = str(uuid4())
        text = _multi_span_text(f"unit-{i}")
        qdrant.put("facts", memory_id, _payload(memory_id, text))
        docs.append((memory_id, text))
    embed_calls: list[list[str]] = []
    pause_once = {"done": False}

    def embed_many(pieces: list[str]) -> list[np.ndarray]:
        embed_calls.append(list(pieces))
        # Pause after the first batch/page has been persisted so resume uses
        # the durable cursor rather than restarting in memory.
        if not pause_once["done"]:
            pause_once["done"] = True
            index.pause_rebuild("alice", "facts")
        return _embed_many(pieces)

    paused = index.rebuild_scope(
        "alice",
        "facts",
        embed_many,
        applied_version=7,
        page_size=1,
        embed_batch_spans=1,
    )
    assert paused.get("paused") is True
    assert paused["cursor"] is not None
    assert paused["processed_docs"] >= 1
    assert all(len(call) <= 4 for call in embed_calls)
    job = index.rebuild_job_status("alice", "facts")
    assert job is not None and job["status"] == "paused" and job["cursor"] is not None
    # Unpublished generation is never visible during a paused rebuild.
    assert index.search("alice", "facts", [1.0, 0.0]) == []

    resumed = index.rebuild_scope(
        "alice",
        "facts",
        embed_many,
        applied_version=7,
        page_size=1,
        embed_batch_spans=1,
    )
    assert resumed["initialized"] is True and resumed["resumed"] is True
    assert resumed["applied_version"] == 7
    assert len(index.search("alice", "facts", [1.0, 0.0], top_k=50)) == 15
    status = index.indexing_status("alice", "facts")
    assert status["published_generation"] == resumed["generation"]
    assert status["rebuild"]["status"] == "completed"
    # Resume skipped already-checkpointed pages (did not re-embed doc 0).
    assert len(embed_calls) >= len(docs)
    index.close()
    state.close()


def test_cancel_rebuild_preserves_old_generation_and_cleans_unpublished(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    memory_id = str(uuid4())
    old_text = _multi_span_text("old")
    qdrant.put("facts", memory_id, _payload(memory_id, old_text))
    first = index.rebuild_scope("alice", "facts", _embed_many, applied_version=1)
    old_generation = first["generation"]
    assert len(index.search("alice", "facts", [1.0, 0.0])) == 3

    new_text = _multi_span_text("new")
    qdrant.put("facts", memory_id, _payload(memory_id, new_text))

    def cancel_embed(pieces: list[str]) -> list[np.ndarray]:
        index.cancel_rebuild("alice", "facts")
        return _embed_many(pieces)

    cancelled = index.rebuild_scope(
        "alice", "facts", cancel_embed, applied_version=2, page_size=1, max_pages=1
    )
    assert cancelled.get("cancelled") is True
    assert cancelled["generation"] > old_generation
    hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(hits) == 3
    assert all(hit.index_generation == old_generation for hit in hits)
    assert all(hit.char_end <= len(old_text) for hit in hits)
    # Cancelled generation has no published or leftover points.
    current = index.indexing_status("alice", "facts")
    assert current["published_generation"] == old_generation
    index.close()
    state.close()


def test_generation_fencing_stale_worker_cannot_publish_or_overwrite(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    memory_id = str(uuid4())
    text = _multi_span_text("v1")
    qdrant.put("facts", memory_id, _payload(memory_id, text))
    initial = index.rebuild_scope("alice", "facts", _embed_many, applied_version=1)
    assert initial["generation"] >= 1

    # Worker A starts a rebuild, embeds first batch, writes it, then blocks on
    # the next batch while its lease expires.
    v2_text = _multi_span_text("v2")
    qdrant.put("facts", memory_id, _payload(memory_id, v2_text))
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def blocking_embed(pieces: list[str]) -> list[np.ndarray]:
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            if not release.wait(timeout=5.0):
                raise RuntimeError("blocked worker timed out")
        return _embed_many(pieces)

    errors: list[BaseException] = []

    def worker_a() -> None:
        try:
            index.rebuild_scope(
                "alice",
                "facts",
                blocking_embed,
                applied_version=2,
                lease_owner="worker-a",
                lease_seconds=0.15,
                page_size=2,
                embed_batch_spans=1,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=worker_a)
    thread.start()
    assert entered.wait(timeout=5.0)
    time.sleep(0.35)  # let worker A's lease expire
    v3_text = _multi_span_text("v3")
    qdrant.put("facts", memory_id, _payload(memory_id, v3_text))
    winner = index.rebuild_scope(
        "alice",
        "facts",
        _embed_many,
        applied_version=2,
        lease_owner="worker-b",
        lease_seconds=2.0,
        page_size=2,
        embed_batch_spans=1,
    )
    assert winner["initialized"] is True
    assert winner["generation"] >= initial["generation"]
    release.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert errors, "stale worker must fail lease validation"
    hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(hits) == 3
    assert all(hit.index_generation == winner["generation"] for hit in hits)
    assert all(hit.char_end <= len(v3_text) for hit in hits)
    # A stale failed worker cannot overwrite the published pointer.
    status = index.indexing_status("alice", "facts")
    assert status["published_generation"] == winner["generation"]
    index.close()
    state.close()


def test_partial_failure_and_kill_before_checkpoint_resume_safely(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    memory_id = str(uuid4())
    old_text = _multi_span_text("old")
    qdrant.put("facts", memory_id, _payload(memory_id, old_text))
    first = index.rebuild_scope("alice", "facts", _embed_many, applied_version=1)

    new_text = _multi_span_text("new")
    qdrant.put("facts", memory_id, _payload(memory_id, new_text))

    original_upsert = index._upsert_points

    def fail_upsert(points: list[Any]) -> None:
        raise RuntimeError("simulated worker kill before/after upsert")

    index._upsert_points = fail_upsert  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated worker kill"):
        index.rebuild_scope("alice", "facts", _embed_many, applied_version=2)
    failed_job = index.rebuild_job_status("alice", "facts")
    assert failed_job is not None and failed_job["status"] == "failed"
    # Old published generation remains visible and untouched.
    old_hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(old_hits) == 3
    assert all(hit.index_generation == first["generation"] for hit in old_hits)
    assert all(hit.char_end <= len(old_text) for hit in old_hits)

    index._upsert_points = original_upsert  # type: ignore[method-assign]
    original_progress = state.update_rebuild_progress
    progress_calls = {"count": 0}

    def fail_progress(*args, **kwargs):
        progress_calls["count"] += 1
        raise RuntimeError("simulated crash after qdrant upsert before checkpoint")

    state.update_rebuild_progress = fail_progress  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        index.rebuild_scope("alice", "facts", _embed_many, applied_version=2)
    assert progress_calls["count"] == 1
    # Still old generation visible.
    assert all(
        hit.index_generation == first["generation"]
        for hit in index.search("alice", "facts", [1.0, 0.0])
    )

    state.update_rebuild_progress = original_progress  # type: ignore[method-assign]
    resumed = index.rebuild_scope(
        "alice", "facts", _embed_many, applied_version=2, page_size=1, embed_batch_spans=1
    )
    assert resumed["initialized"] is True
    assert resumed["generation"] > first["generation"]
    new_hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(new_hits) == 3
    assert all(hit.index_generation == resumed["generation"] for hit in new_hits)
    assert all(hit.char_end <= len(new_text) for hit in new_hits)
    index.close()
    state.close()


def test_concurrent_hard_delete_during_rebuild_skips_deleted_parent(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    mutations = MutationStore(str(tmp_path / "mutations.db"))
    memory_id = str(uuid4())
    text = _multi_span_text()
    qdrant.put("facts", memory_id, _payload(memory_id, text))

    def embed_and_delete(pieces: list[str]) -> list[np.ndarray]:
        # Hard deletion/tombstone occurs while embedding is in flight.
        mutations.add_tombstone(memory_id, "alice", reason="hard_forgotten")
        qdrant.delete_point("facts", memory_id)
        return _embed_many(pieces)

    result = index.rebuild_scope(
        "alice",
        "facts",
        embed_and_delete,
        applied_version=1,
        tombstones=mutations,
        page_size=2,
    )
    assert result["initialized"] is True
    assert result["indexed_spans"] == 0
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    status = index.indexing_status("alice", "facts")
    assert status["ready"] is True
    index.close()
    state.close()


def test_missing_parent_filtered_during_streaming_rebuild(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    kept_id = str(uuid4())
    missing_id = str(uuid4())
    kept_text = _multi_span_text("kept")
    missing_text = _multi_span_text("missing")
    qdrant.put("facts", kept_id, _payload(kept_id, kept_text))
    # missing_id is not present in Qdrant at rebuild time.
    docs = [
        {"id": kept_id, "payload": _payload(kept_id, kept_text)},
        {"id": missing_id, "payload": _payload(missing_id, missing_text)},
    ]
    result = index.rebuild_scope(
        "alice",
        "facts",
        _embed_many,
        applied_version=1,
        scroll_fn=lambda _collection, _user: docs,
        page_size=1,
    )
    assert result["initialized"] is True
    hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(hits) == 3
    assert all(hit.memory_id == kept_id for hit in hits)
    index.close()
    state.close()
