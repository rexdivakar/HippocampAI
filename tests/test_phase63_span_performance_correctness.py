"""Phase 63: span-index batch performance, fencing, validation and evidence fallback."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from hippocampai.consistency.store import MutationStore
from hippocampai.hierarchy import build_hierarchy_metadata, select_hierarchy_excerpt
from hippocampai.hierarchy.span_index import QdrantSpanVectorIndex
from hippocampai.hierarchy.span_index_state import SpanIndexStateStore
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _ClientProxy:
    """Expose an in-memory Qdrant client without the ``_client`` hint.

    HybridRetriever treats explicit ``location == ':memory:'`` clients as
    ephemeral and skips persistent lexical DB creation; wrapping keeps unit
    tests on the production batched lexical/span write path while staying
    fully in-process.
    """

    def __init__(self) -> None:
        from qdrant_client import QdrantClient as _QdrantClient

        self._real = _QdrantClient(":memory:")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class _LocalQdrantStore:
    def __init__(self, dimension: int = 2) -> None:
        self.client = _ClientProxy()
        self.collection_facts = "facts"
        self.collection_prefs = "prefs"
        self.dimension = dimension
        self.hnsw_m = 16
        self.ef_construction = 32
        self.ef_search = 32
        self.indexing_threshold = 0
        for name in (self.collection_facts, self.collection_prefs):
            self.client.create_collection(
                name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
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
    result: list[np.ndarray] = []
    for piece in pieces:
        lowered = piece.casefold()
        result.append(
            np.array(
                [1.0, 0.0]
                if ("lighthouse" in lowered or "harbor" in lowered)
                else [0.0, 1.0],
                dtype=np.float32,
            )
        )
    return result


class _Embedder:
    dimension = 2
    model_name = "m1"

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        return _embed_many(texts)

    def encode_single(self, text: str) -> np.ndarray:
        return _embed_many([text])[0]


def _text(tag: str) -> str:
    return "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            f"alice: the lighthouse launch code {tag} is for the harbor.",
            "bob: harbor ferry schedule changed on Monday.",
        ]
    )


def _payload(
    memory_id: str,
    text: str,
    *,
    user_id: str = "alice",
    version: str | None = None,
) -> dict[str, Any]:
    now = version or datetime.now(timezone.utc).isoformat()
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
        sync_queue_size=4,
        sync_max_batches=2,
        sync_step_budget_seconds=0.2,
    )
    return qdrant, state, index


def _retriever(
    tmp_path,
    qdrant,
    *,
    span_index: Any = None,
    lexical_name: str = "lexical.db",
    **kwargs: Any,
) -> HybridRetriever:
    return HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=object(),
        lexical_db_path=str(tmp_path / lexical_name),
        bm25_backend="fts5",
        span_index=span_index,
        **kwargs,
    )


def _emit_create(store: MutationStore, user_id: str, memory_id: str, collection: str) -> None:
    record, _ = store.begin_operation(
        user_id=user_id,
        memory_id=memory_id,
        operation="create",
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
            "create": True,
            "deleted": False,
        },
        fencing_token=record.fencing_token,
        owner="test-worker",
    )


def test_span_batch_upsert_is_bulk_verified_idempotent_and_parent_versioned(tmp_path):
    _qdrant, state, index = _make_index(tmp_path)
    texts = {"m1": _text("v1-alpha"), "m2": _text("v1-beta")}
    prepared = [
        (
            "alice",
            "facts",
            memory_id,
            text,
            build_hierarchy_metadata(memory_id, text, "alice", "s1"),
            "2026-01-01T00:00:00Z",
        )
        for memory_id, text in texts.items()
    ]
    embed_calls: list[list[str]] = []

    def embed(pieces: list[str]) -> list[np.ndarray]:
        embed_calls.append(list(pieces))
        return _embed_many(pieces)

    counters = {"delete": 0, "upsert": 0, "count": 0}
    original_delete = index._delete_by_filter
    original_upsert = index._upsert_points
    original_count = index._count_points

    def counted_delete(query_filter: Any, **kwargs: Any) -> int:
        counters["delete"] += 1
        return original_delete(query_filter, **kwargs)

    def counted_upsert(points: list[Any]) -> None:
        counters["upsert"] += 1
        original_upsert(points)

    def counted_count(query_filter: Any) -> int:
        counters["count"] += 1
        return original_count(query_filter)

    index._delete_by_filter = counted_delete  # type: ignore[method-assign]
    index._upsert_points = counted_upsert  # type: ignore[method-assign]
    index._count_points = counted_count  # type: ignore[method-assign]

    counts = index.upsert_memory_spans_batch(prepared, embed)
    assert counts == {("alice", "facts", "m1"): 3, ("alice", "facts", "m2"): 3}
    # One embed, one delete, one upsert and one verification count for the scope.
    assert len(embed_calls) == 1 and len(embed_calls[0]) == 6
    assert counters == {"delete": 1, "upsert": 1, "count": 1}
    outbox = state.outbox_counts(user_id="alice")
    assert outbox["completed"] == 2 and outbox["pending"] == 0 and outbox["failed"] == 0

    hits = index.search("alice", "facts", [1.0, 0.0], top_k=20)
    assert len(hits) == 6
    assert all(hit.parent_version == "2026-01-01T00:00:00Z" for hit in hits)
    expected_digest = {
        memory_id: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for memory_id, text in texts.items()
    }
    assert all(
        hit.parent_text_sha256 == expected_digest[hit.memory_id] for hit in hits
    )

    # Replacing one memory is idempotent: no duplicate/old ranges survive.
    replacement = _text("v2-updated")
    index.upsert_memory_spans_batch(
        [
            (
                "alice",
                "facts",
                "m1",
                replacement,
                build_hierarchy_metadata("m1", replacement, "alice", "s1"),
                "2026-01-02T00:00:00Z",
            )
        ],
        embed,
    )
    m1_hits = index.search("alice", "facts", [1.0, 0.0], top_k=20)
    m1_only = [hit for hit in m1_hits if hit.memory_id == "m1"]
    m2_only = [hit for hit in m1_hits if hit.memory_id == "m2"]
    assert len(m1_only) == 3 and len(m2_only) == 3
    assert all(hit.char_end <= len(replacement) for hit in m1_only)
    assert all(hit.parent_version == "2026-01-02T00:00:00Z" for hit in m1_only)
    assert state.outbox_counts(user_id="alice")["completed"] == 3

    # Stale lease after embedding must prevent any Qdrant write and fail the
    # outbox row retryably instead of resurrecting older span points.
    stale_text = _text("v3-stale")
    guard_calls = {"count": 0}

    def stale_guard() -> None:
        guard_calls["count"] += 1
        if guard_calls["count"] == 2:
            raise RuntimeError("stale worker lease fenced")

    with pytest.raises(RuntimeError, match="stale worker lease fenced"):
        index.upsert_memory_spans_batch(
            [
                (
                    "alice",
                    "facts",
                    "m3",
                    stale_text,
                    build_hierarchy_metadata("m3", stale_text, "alice", "s1"),
                    "2026-01-03T00:00:00Z",
                )
            ],
            embed,
            lease_guard=stale_guard,
        )
    assert index.search("alice", "facts", [1.0, 0.0], top_k=20) == m1_hits
    stale_rows = [
        row
        for row in state.list_outbox(user_id="alice", limit=50)
        if row["memory_id"] == "m3"
    ]
    assert len(stale_rows) == 1
    assert stale_rows[0]["status"] == "pending"
    assert stale_rows[0]["attempts"] == 1
    assert "stale worker lease fenced" in str(stale_rows[0]["last_error"])

    # Verification mismatch must fail visibly and leave a retryable outbox row.
    index._upsert_points = lambda points: None  # type: ignore[method-assign]
    bad_text = _text("v4-verify-fail")
    with pytest.raises(RuntimeError, match="verification failed"):
        index.upsert_memory_spans_batch(
            [
                (
                    "alice",
                    "facts",
                    "m4",
                    bad_text,
                    build_hierarchy_metadata("m4", bad_text, "alice", "s1"),
                    "2026-01-04T00:00:00Z",
                )
            ],
            embed,
        )
    bad_rows = [
        row
        for row in state.list_outbox(user_id="alice", limit=50)
        if row["memory_id"] == "m4"
    ]
    assert len(bad_rows) == 1 and bad_rows[0]["status"] == "pending"
    assert "verification failed" in str(bad_rows[0]["last_error"])
    index.close()
    state.close()


def test_inline_batch_cleanup_removes_stale_spans_for_ineligible_updates(tmp_path):
    qdrant, state, index = _make_index(tmp_path)
    retriever = _retriever(tmp_path, qdrant, span_index=index)
    text_m1 = _text("cleanup-one")
    text_m2 = _text("cleanup-two")
    retriever.add_many_to_corpus(
        [
            ("m1", text_m1, "facts", "alice", _payload("m1", text_m1)),
            ("m2", text_m2, "facts", "alice", _payload("m2", text_m2)),
        ]
    )
    assert len(index.search("alice", "facts", [1.0, 0.0], top_k=20)) == 6

    # Updating m1 to a single-span hierarchy must remove old child spans while
    # keeping m2's spans intact, with durable delete intents completed.
    single = "alice: one short garden note only."
    single_payload = _payload("m1", single, version="2026-02-01T00:00:00Z")
    assert len(single_payload["hierarchy"]["nodes"]) == 1
    retriever.add_many_to_corpus([("m1", single, "facts", "alice", single_payload)])
    remaining = index.search("alice", "facts", [1.0, 0.0], top_k=20)
    assert len(remaining) == 3
    assert all(hit.memory_id == "m2" for hit in remaining)
    rows = state.list_outbox(user_id="alice", limit=50)
    cleanup_rows = [
        row for row in rows if row["memory_id"] == "m1" and row["action"] == "delete"
    ]
    assert cleanup_rows and all(row["status"] == "completed" for row in cleanup_rows)
    assert state.outbox_counts(user_id="alice")["pending"] == 0
    assert "alice" not in retriever._span_inline_failed_users

    # A quarantined update is inactive and must also scrub prior spans.
    quarantined_payload = _payload("m2", text_m2)
    quarantined_payload["metadata"] = {"trust": {"quarantined": True}}
    retriever.add_many_to_corpus([("m2", text_m2, "facts", "alice", quarantined_payload)])
    assert index.search("alice", "facts", [1.0, 0.0], top_k=20) == []
    assert state.outbox_counts(user_id="alice")["pending"] == 0
    retriever.close_lexical_store()
    index.close()
    state.close()


def test_fresh_finalize_uses_inclusive_count_for_quarantined_points_and_initializes_spans(
    tmp_path,
):
    class _QuarantineQdrant:
        collection_facts = "facts"
        collection_prefs = "prefs"
        dimension = 2

        def __init__(self, *, raw_facts: int, raw_mismatch: bool = False) -> None:
            self.raw_facts = raw_facts
            self.raw_mismatch = raw_mismatch

        def count_filtered(self, collection_name: str, filters: Any = None, *, exact: bool = True) -> int:
            # Active count excludes the quarantined point in facts.
            return 0 if collection_name == "facts" else 1

        def count_filtered_raw(self, collection_name: str, filters: Any = None, *, exact: bool = True) -> int:
            if collection_name == "facts":
                return self.raw_facts + (1 if self.raw_mismatch else 0)
            return 1

    class _SpanFinalizeSpy:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int]] = []

        def sync_tenant(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("fresh finalize must not trigger a span rebuild")

        def delete_memories_batch(
            self, user_id: str, collection: str, memory_ids: list[str]
        ) -> int:
            return 0

        def initialize_scope_checkpoint(
            self, user_id: str, collection: str, applied_version: int
        ) -> bool:
            self.calls.append((user_id, collection, applied_version))
            return True

    qdrant = _QuarantineQdrant(raw_facts=1)
    mutations = MutationStore(str(tmp_path / "mutations.db"))
    _emit_create(mutations, "alice", "m1", "facts")
    _emit_create(mutations, "alice", "m2", "prefs")
    retriever = _retriever(tmp_path, qdrant, span_index=None)
    spy = _SpanFinalizeSpy()
    retriever._span_index = spy
    retriever.configure_lexical_sync(mutations)
    retriever.add_many_to_corpus(
        [
            ("m1", "alice: lighthouse note", "facts", "alice", None),
            ("m2", "alice: harbor preference", "prefs", "alice", None),
        ]
    )
    assert retriever.finalize_lexical_write("alice") is True
    assert retriever._lexical_store is not None
    assert retriever._lexical_store.get_sync_state("alice") == {
        "applied_version": 2,
        "initialized": True,
    }
    assert spy.calls == [("alice", "facts", 2), ("alice", "prefs", 2)]

    # A raw-count mismatch (legacy extra point) still rejects initialization.
    bad_qdrant = _QuarantineQdrant(raw_facts=1, raw_mismatch=True)
    bad_mutations = MutationStore(str(tmp_path / "bad_mutations.db"))
    _emit_create(bad_mutations, "bob", "b1", "facts")
    _emit_create(bad_mutations, "bob", "b2", "prefs")
    bad_retriever = _retriever(tmp_path, bad_qdrant, span_index=None, lexical_name="bad_lex.db")
    bad_spy = _SpanFinalizeSpy()
    bad_retriever._span_index = bad_spy
    bad_retriever.configure_lexical_sync(bad_mutations)
    bad_retriever.add_many_to_corpus(
        [
            ("b1", "bob: lighthouse note", "facts", "bob", None),
            ("b2", "bob: harbor preference", "prefs", "bob", None),
        ]
    )
    assert bad_retriever.finalize_lexical_write("bob") is False
    assert bad_spy.calls == []

    # Inline span failure blocks fresh span checkpoint initialization.
    failed_qdrant = _QuarantineQdrant(raw_facts=1)
    failed_mutations = MutationStore(str(tmp_path / "failed_mutations.db"))
    _emit_create(failed_mutations, "carol", "c1", "facts")
    _emit_create(failed_mutations, "carol", "c2", "prefs")
    failed_retriever = _retriever(
        tmp_path, failed_qdrant, span_index=None, lexical_name="failed_lex.db"
    )
    failed_spy = _SpanFinalizeSpy()
    failed_retriever._span_index = failed_spy
    failed_retriever._span_inline_failed_users.add("carol")
    failed_retriever.configure_lexical_sync(failed_mutations)
    failed_retriever.add_many_to_corpus(
        [
            ("c1", "carol: lighthouse note", "facts", "carol", None),
            ("c2", "carol: harbor preference", "prefs", "carol", None),
        ]
    )
    assert failed_retriever.finalize_lexical_write("carol") is True
    assert failed_spy.calls == []
    retriever.close_lexical_store()
    bad_retriever.close_lexical_store()
    failed_retriever.close_lexical_store()


def test_span_search_validates_parent_version_hashes_offsets_and_limits(tmp_path):
    text = _text("validation")
    payload = _payload("m1", text, version="2026-03-01T00:00:00Z")
    nodes = payload["hierarchy"]["nodes"]
    valid_span = {
        "span_id": nodes[1]["node_id"],
        "char_start": nodes[1]["char_start"],
        "char_end": nodes[1]["char_end"],
        "text_sha256": nodes[1]["text_sha256"],
        "parent_version": "2026-03-01T00:00:00Z",
        "parent_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    stale_version = {**valid_span, "span_id": "stale-version", "parent_version": "old"}
    stale_parent_hash = {
        **valid_span,
        "span_id": "stale-parent",
        "parent_text_sha256": "0" * 64,
    }
    stale_slice = {**valid_span, "span_id": "stale-slice", "text_sha256": "1" * 64}
    bad_offsets = {
        **valid_span,
        "span_id": "bad-offsets",
        "char_start": 0,
        "char_end": len(text) + 10,
    }

    class _FakeSpanIndex:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] | None = None

        def search_parent_spans(
            self, user_id: str, collection: str, query_vector: Any, **kwargs: Any
        ) -> list[dict[str, Any]]:
            self.kwargs = kwargs
            return [
                {
                    "memory_id": "m1",
                    "score": 0.81,
                    "spans": [
                        valid_span,
                        stale_version,
                        stale_parent_hash,
                        stale_slice,
                        bad_offsets,
                    ],
                }
            ]

    qdrant = _LocalQdrantStore()
    fake_index = _FakeSpanIndex()
    retriever = _retriever(
        tmp_path,
        qdrant,
        span_index=fake_index,
        span_query_max_parents=5,
        span_query_max_spans_per_parent=2,
        span_query_min_score=0.25,
    )
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("m1", {"id": "m1", "payload": payload, "score": 1.0})
    ]
    hits = retriever._search_span_vector_candidates(
        candidates,
        [1.0, 0.0],
        {"user_id": "alice"},
        ["facts"],
        k=10,
    )
    assert hits == {"m1": [valid_span]}
    assert fake_index.kwargs == {
        "top_k_parents": 5,
        "max_spans_per_parent": 2,
        "min_score": 0.25,
    }
    retriever.close_lexical_store()


def test_preferred_span_ranges_expand_evidence_pack_budget_and_reject_stale(tmp_path):
    lines = [
        "bob: ordinary gardening notes about tomatoes and weekend recipes.",
        "alice: the lighthouse launch code North-Star-42 is for the harbor.",
        "bob: the harbor ferry schedule changed to the winter timetable too.",
    ]
    text = "\n".join(lines)
    payload = _payload("mem-evidence", text)
    hierarchy = payload["hierarchy"]
    nodes = hierarchy["nodes"]
    assert len(nodes) == 3
    query = "where is the lighthouse harbor launch code"

    # A tiny preferred span that lacks the answer must expand into the
    # query-relevant parent evidence instead of returning only a snippet.
    filler_range = {
        "span_id": nodes[0]["node_id"],
        "char_start": nodes[0]["char_start"],
        "char_end": nodes[0]["char_end"],
        "text_sha256": nodes[0]["text_sha256"],
    }
    selection = select_hierarchy_excerpt(
        payload,
        query,
        500,
        preferred_span_ids=[nodes[0]["node_id"]],
        preferred_span_ranges=[filler_range],
    )
    assert selection is not None
    excerpt, provenance = selection
    assert "North-Star-42" in excerpt
    assert "lighthouse" in excerpt
    assert len(excerpt) <= 500
    assert provenance["expanded_to_parent_context"] is True
    assert provenance["span_count"] >= 2
    assert provenance["char_ranges"]
    for start, end in provenance["char_ranges"]:
        assert text[start:end] in excerpt

    # Stale parent version/hash preferred slices are ignored in favor of
    # query-aware hierarchy selection that still preserves evidence.
    evidence_range = {
        "span_id": nodes[1]["node_id"],
        "char_start": nodes[1]["char_start"],
        "char_end": nodes[1]["char_end"],
        "text_sha256": nodes[1]["text_sha256"],
        "parent_version": "stale-version",
        "parent_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    stale_selection = select_hierarchy_excerpt(
        payload,
        query,
        300,
        preferred_span_ranges=[evidence_range],
    )
    assert stale_selection is not None
    stale_excerpt, stale_provenance = stale_selection
    assert "North-Star-42" in stale_excerpt
    assert stale_provenance["hierarchy_source"] != "preferred_span_vector"

    bad_hash_range = {
        **evidence_range,
        "parent_version": payload["updated_at"],
        "text_sha256": "f" * 64,
    }
    hash_selection = select_hierarchy_excerpt(
        payload,
        query,
        300,
        preferred_span_ranges=[bad_hash_range],
    )
    assert hash_selection is not None
    hash_excerpt, hash_provenance = hash_selection
    assert "North-Star-42" in hash_excerpt
    assert hash_provenance["hierarchy_source"] != "preferred_span_vector"

    # Multiple preferred ranges that exceed the budget pack the highest-ranked
    # fitting range without overflowing or breaking source slices.
    first_range = {
        "span_id": nodes[0]["node_id"],
        "char_start": nodes[0]["char_start"],
        "char_end": nodes[0]["char_end"],
        "text_sha256": nodes[0]["text_sha256"],
    }
    second_range = {
        "span_id": nodes[1]["node_id"],
        "char_start": nodes[1]["char_start"],
        "char_end": nodes[1]["char_end"],
        "text_sha256": nodes[1]["text_sha256"],
    }
    budget = len(lines[0]) + 10
    packed = select_hierarchy_excerpt(
        payload,
        query,
        budget,
        preferred_span_ranges=[first_range, second_range],
    )
    assert packed is not None
    packed_excerpt, packed_provenance = packed
    assert len(packed_excerpt) <= budget
    assert packed_excerpt == lines[0]
    assert packed_provenance["span_count"] == 1
    assert packed_provenance["truncated_span"] is False

    # An oversized single preferred span falls back to a query-centered window.
    long_text = (
        "alice: " + ("ordinary filler detail " * 12) + "lighthouse North-Star-42 "
        + ("ordinary filler detail " * 12)
    )
    long_payload = _payload("mem-long", long_text)
    long_selection = select_hierarchy_excerpt(
        long_payload,
        "lighthouse North-Star-42",
        120,
        preferred_span_ranges=[
            {
                "span_id": "whole",
                "char_start": 0,
                "char_end": len(long_text),
                "text_sha256": hashlib.sha256(long_text.encode("utf-8")).hexdigest(),
            }
        ],
    )
    assert long_selection is not None
    long_excerpt, long_provenance = long_selection
    assert len(long_excerpt) <= 120
    assert "lighthouse" in long_excerpt
    assert long_provenance["truncated_span"] is True


def test_outbox_superseded_rows_never_resurrect_and_checkpoint_init_is_guarded(tmp_path):
    state = SpanIndexStateStore(str(tmp_path / "outbox.db"))
    old = state.enqueue_outbox("alice", "facts", "m1", "upsert")
    new = state.enqueue_outbox("alice", "facts", "m1", "delete")
    assert state.fail_unleased_outbox(old, "late failure") == "superseded"
    counts = state.fail_unleased_outbox_batch([old, new], "transient error")
    assert counts == {"pending": 1, "failed": 0, "other": 1}
    statuses = {
        row["operation_id"]: row["status"]
        for row in state.list_outbox(user_id="alice", limit=10)
    }
    assert statuses[old] == "superseded"
    assert statuses[new] == "pending"
    completed = state.complete_unleased_outbox_batch([old, new])
    assert completed == [new]
    statuses = {
        row["operation_id"]: row["status"]
        for row in state.list_outbox(user_id="alice", limit=10)
    }
    assert statuses[old] == "superseded"
    assert statuses[new] == "completed"
    assert state.complete_unleased_outbox_batch([old, new]) == []
    assert state.fail_unleased_outbox(old, "another late failure") == "superseded"

    qdrant, index_state, index = _make_index(tmp_path)
    text = _text("init-check")
    index.upsert_memory_spans_batch(
        [
            (
                "alice",
                "facts",
                "m1",
                text,
                build_hierarchy_metadata("m1", text, "alice", "s1"),
                "2026-04-01T00:00:00Z",
            )
        ],
        _embed_many,
    )
    assert index.initialize_scope_checkpoint("alice", "facts", 4) is True
    scope = index_state.get_scope_state("alice", "facts", backend="qdrant")
    assert scope is not None and scope["initialized"] == 1
    assert scope["applied_version"] == 4
    # Existing initialized scope is never advanced by fresh-finalize replay.
    assert index.initialize_scope_checkpoint("alice", "facts", 99) is False
    scope = index_state.get_scope_state("alice", "facts", backend="qdrant")
    assert scope is not None and scope["applied_version"] == 4
    # Pending outbox intent blocks fresh checkpoint initialization.
    index._write_scope_signature("bob", "facts")
    index_state.enqueue_outbox("bob", "facts", "b1", "upsert")
    assert index.initialize_scope_checkpoint("bob", "facts", 2) is False
    bob_scope = index_state.get_scope_state("bob", "facts", backend="qdrant")
    assert bob_scope is not None and bob_scope["initialized"] == 0
    index.close()
    index_state.close()
    state.close()
