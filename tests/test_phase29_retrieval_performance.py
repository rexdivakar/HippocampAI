"""Phase 29 tests: retrieval profiles, FTS5/exact matching, graph budgets, lifecycle filtering."""

from __future__ import annotations

import threading

import networkx as nx
import numpy as np
import pytest

from hippocampai.graph.knowledge_graph import NodeType
from hippocampai.models.memory import Memory
from hippocampai.models.search import SearchMode
from hippocampai.pipeline.dedup import MemoryDeduplicator
from hippocampai.retrieval.fts5 import SQLiteFTS5Retriever, fts5_available
from hippocampai.retrieval.graph_retriever import GraphRetriever
from hippocampai.retrieval.identifiers import exact_identifier_score, extract_identifiers
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.retrieval.rrf import reciprocal_rank_fusion

pytestmark = pytest.mark.unit


def _payload(doc_id: str, user_id: str, text: str, **overrides) -> dict:
    payload = {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": "s1",
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }
    payload.update(overrides)
    return payload


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points=None):
        self.points = points or []
        self.search_limits: list[tuple[str, int]] = []
        self.scroll_calls: list[tuple[str, str]] = []

    def add(self, doc_id: str, payload: dict, collection: str = "facts"):
        self.points.append({"id": doc_id, "payload": payload, "collection": collection})

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        user_id = (filters or {}).get("user_id")
        self.scroll_calls.append((collection_name, user_id))
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]

    def scroll(self, collection_name, filters=None, limit=10000):
        return self.scroll_all(collection_name, filters=filters)[:limit]

    def search(self, collection_name, vector, limit=100, filters=None):
        self.search_limits.append((collection_name, limit))
        user_id = (filters or {}).get("user_id")
        docs = [
            {"id": p["id"], "score": 1.0 - i / 10.0, "payload": p["payload"]}
            for i, p in enumerate(self.points)
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]
        return docs[:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["id"] in wanted
        ]


class _StubEmbedder:
    def __init__(self):
        self.calls = 0

    def encode_single(self, text):
        self.calls += 1
        return np.array([0.1, 0.2], dtype=np.float32)


class _RecordingReranker:
    def __init__(self, score: float = 5.0, step: float = 0.0):
        self.batches: list[list[str]] = []
        self.score = score
        self.step = step

    def rerank(self, query, candidates, top_k=20):
        self.batches.append([doc_id for doc_id, _, _ in candidates])
        return [
            (doc_id, text, score, self.score - index * self.step)
            for index, (doc_id, text, score) in enumerate(candidates)
        ][:top_k]


def test_rrf_separates_depth_from_constant_and_normalizes_active_arms():
    ranking = [(f"d{i}", 0.0) for i in range(10)]
    fused = reciprocal_rank_fusion([ranking], k=3, c=60, normalize=True)
    # Depth k=3, not the RRF constant 60, limits each arm's contribution.
    assert [doc_id for doc_id, _ in fused] == ["d0", "d1", "d2"]
    assert fused[0][1] == pytest.approx(1.0)
    assert fused[1][1] < 1.0

    two_arms = reciprocal_rank_fusion([ranking[:3], ranking[:3]], k=3, c=10, normalize=True)
    assert two_arms[0][1] == pytest.approx(1.0)
    reversed_arms = reciprocal_rank_fusion(
        [ranking[:3], list(reversed(ranking[:3]))], k=3, c=10, normalize=True
    )
    assert all(0.0 <= score <= 1.0 for _, score in reversed_arms)

    one_empty = reciprocal_rank_fusion([ranking[:3], []], k=3, c=10, normalize=True)
    assert one_empty[0][1] == pytest.approx(1.0)


def test_fts5_incremental_update_remove_and_search():
    if not fts5_available():
        pytest.skip("SQLite FTS5 is not available")
    index = SQLiteFTS5Retriever([("a", "alpha violet telescope"), ("b", "beta cobalt bicycle")])
    assert [doc_id for doc_id, _ in index.search_with_ids("telescope")] == ["a"]
    index.add_document("c", "gamma violet lantern")
    assert {doc_id for doc_id, _ in index.search_with_ids("violet")} == {"a", "c"}
    assert index.update_document("a", "alpha emerald compass") is True
    assert index.search_with_ids("telescope") == []
    assert [doc_id for doc_id, _ in index.search_with_ids("emerald")] == ["a"]
    assert index.remove_document("b") is True
    assert index.search_with_ids("cobalt") == []
    # Search indices map back through the current corpus.
    hits = index.search("emerald", top_k=5)
    assert hits and index.corpus[hits[0][0]] == "alpha emerald compass"
    assert "alpha emerald compass" in index.corpus


def test_exact_identifiers_are_extracted_scored_and_ranked():
    identifiers = extract_identifiers('Find order "INV-2026-0042" for user@example.com')
    assert "inv-2026-0042" in identifiers
    assert "user@example.com" in identifiers
    assert (
        exact_identifier_score(identifiers, "Order INV-2026-0042 belongs to user@example.com")
        == 1.0
    )
    assert exact_identifier_score(identifiers, "No identifiers here") == 0.0

    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "Reference INV 2026 0042 spaced format"))
    qdrant.add("m2", _payload("m2", "alice", "Reference INV-2026-0042 exact format"))
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_backend="fts5" if fts5_available() else "rank-bm25",
    )
    results = retriever.retrieve(
        "INV-2026-0042", "alice", k=5, search_mode=SearchMode.HYBRID, enable_reranking=False
    )
    assert results[0].memory.id == "m2"
    assert results[0].breakdown["exact"] == pytest.approx(1.0)


def test_lexical_cache_is_bounded_by_bytes_and_document_counts():
    qdrant = _FakeQdrant()
    long_text = "z" * 300
    for i in range(4):
        qdrant.add(f"u{i}m", _payload(f"u{i}m", f"u{i}", f"{long_text} token{i}"))
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_max_tenants=10,
        bm25_max_bytes=500,
        bm25_max_documents=10,
    )
    for i in range(4):
        retriever.retrieve(
            f"token{i}", f"u{i}", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
        )
    assert len(retriever._bm25_cache) == 1
    assert retriever._bm25_cache_bytes <= 500 or list(retriever._bm25_cache) == ["u3"]
    assert retriever._bm25_cache_docs <= 10

    qdrant2 = _FakeQdrant()
    for i in range(3):
        qdrant2.add(f"t{i}m", _payload(f"t{i}m", f"t{i}", f"doc{i}"))
    retriever2 = HybridRetriever(
        qdrant_store=qdrant2,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_max_tenants=10,
        bm25_max_bytes=1024 * 1024,
        bm25_max_documents=1,
    )
    for i in range(3):
        retriever2.retrieve(
            f"doc{i}", f"t{i}", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
        )
    assert len(retriever2._bm25_cache) == 1


def test_adaptive_profiles_bound_rerank_single_pass_and_fast_skips():
    qdrant = _FakeQdrant()
    for i in range(30):
        qdrant.add(f"m{i}", _payload(f"m{i}", "alice", f"memory document {i}"))
    reranker = _RecordingReranker(score=-5.0)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=reranker,
        top_k_qdrant=30,
        rerank_max_candidates=20,
        profile="balanced",
        rerank_gating=False,
    )
    results = retriever.retrieve("memory", "alice", k=5)
    assert len(results) == 5
    # Balanced performs one bounded rerank pass over top 3*k candidates.
    assert [len(batch) for batch in reranker.batches] == [15]
    assert results[0].breakdown["profile"] == "balanced"
    assert results[0].breakdown["rerank_calls"] == 1
    assert results[0].breakdown["rerank_pairs"] == 15

    qdrant_deep = _FakeQdrant()
    for i in range(30):
        qdrant_deep.add(f"m{i}", _payload(f"m{i}", "alice", f"memory document {i}"))
    deep_reranker = _RecordingReranker(score=8.0)
    deep = HybridRetriever(
        qdrant_store=qdrant_deep,
        embedder=_StubEmbedder(),
        reranker=deep_reranker,
        top_k_qdrant=30,
        rerank_max_candidates=20,
        profile="deep",
        rerank_gating=False,
    )
    deep.retrieve("memory", "alice", k=5)
    assert [len(batch) for batch in deep_reranker.batches] == [20]

    qdrant_fast = _FakeQdrant()
    for i in range(30):
        qdrant_fast.add(f"m{i}", _payload(f"m{i}", "alice", f"memory document {i}"))
    fast_reranker = _RecordingReranker(score=8.0, step=2.0)
    fast = HybridRetriever(
        qdrant_store=qdrant_fast,
        embedder=_StubEmbedder(),
        reranker=fast_reranker,
        top_k_qdrant=30,
        rerank_max_candidates=20,
        profile="fast",
    )
    fast_results = fast.retrieve("memory", "alice", k=5)
    assert fast_reranker.batches == []
    assert fast_results[0].breakdown["rerank_skipped"] == "fast_profile"


def test_graph_retriever_tenant_filters_before_expansion_and_enforces_budgets():
    graph = nx.DiGraph()
    graph.add_node("entity_python", node_type=NodeType.ENTITY.value)
    graph.add_node("alice_mem", node_type=NodeType.MEMORY.value, user_id="alice")
    graph.add_node("bob_mem", node_type=NodeType.MEMORY.value, user_id="bob")
    graph.add_node("topic_shared", node_type=NodeType.TOPIC.value)
    graph.add_node("bob_extra", node_type=NodeType.MEMORY.value, user_id="bob")
    graph.add_edge("entity_python", "alice_mem", weight=1.0)
    graph.add_edge("entity_python", "bob_mem", weight=1.0)
    graph.add_edge("entity_python", "topic_shared", weight=1.0)
    graph.add_edge("topic_shared", "bob_extra", weight=1.0)

    class FakeKG:
        pass

    kg = FakeKG()
    kg.graph = graph
    kg._entity_index = {"skill_python": "entity_python"}
    kg._user_graphs = {"alice": {"alice_mem"}, "bob": {"bob_mem", "bob_extra"}}
    kg.get_entity_memories = lambda entity_id: ["alice_mem", "bob_mem"]

    entity = type("Entity", (), {"entity_id": "skill_python", "confidence": 1.0})()
    recognizer = type("Recognizer", (), {"extract_entities": lambda self, text: [entity]})()
    retriever = GraphRetriever(kg, recognizer, max_depth=2)
    results = retriever.search("python", "alice", top_k=10)
    assert [doc_id for doc_id, _ in results] == ["alice_mem"]
    assert "bob_mem" not in dict(results) and "bob_extra" not in dict(results)
    assert retriever.last_search_stats["edges_scanned"] <= retriever.max_edges

    # High-degree entity with a tight edge budget terminates early and reports exhaustion.
    big = nx.DiGraph()
    big.add_node("entity_center", node_type=NodeType.ENTITY.value)
    for i in range(200):
        node = f"mem_{i}"
        big.add_node(node, node_type=NodeType.MEMORY.value, user_id="alice")
        big.add_edge("entity_center", node, weight=1.0)
    kg2 = FakeKG()
    kg2.graph = big
    kg2._entity_index = {"skill_python": "entity_center"}
    kg2._user_graphs = {"alice": {f"mem_{i}" for i in range(200)}}
    kg2.get_entity_memories = lambda entity_id: [f"mem_{i}" for i in range(200)]
    budgeted = GraphRetriever(kg2, recognizer, max_depth=2, max_edges=25, max_nodes=20)
    hits = budgeted.search("python", "alice", top_k=5)
    assert len(hits) <= 5
    assert budgeted.last_search_stats["budget_exhausted"] is True
    assert budgeted.last_search_stats["edges_scanned"] <= 26


def test_visibility_filter_replenishes_candidates_and_excludes_lifecycle_states():
    qdrant = _FakeQdrant()
    for i in range(40):
        qdrant.add(f"m{i}", _payload(f"m{i}", "alice", f"alpha memory {i}"))
    # Lifecycle-hidden records are never returned even without visibility_filter.
    qdrant.points[0]["payload"]["is_archived"] = True
    qdrant.points[1]["payload"]["metadata"] = {"quarantined": True}
    qdrant.points[2]["payload"]["metadata"] = {"retracted": True}
    qdrant.points[3]["payload"]["expires_at"] = "2020-01-01T00:00:00+00:00"
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(score=5.0),
        top_k_qdrant=10,
        top_k_final=20,
        profile="deep",
    )
    excluded = {f"m{i}" for i in range(30)}
    results = retriever.retrieve(
        "alpha",
        "alice",
        k=5,
        visibility_filter=lambda pairs: excluded & {doc_id for doc_id, _ in pairs},
    )
    ids = [result.memory.id for result in results]
    assert len(ids) == 5 and not (set(ids) & excluded)
    assert not (set(ids) & {"m0", "m1", "m2", "m3"})
    # First search used top_k_qdrant=10; exclusions forced replenishment with larger budgets.
    limits = [limit for _, limit in qdrant.search_limits]
    assert 10 in limits and any(limit >= 20 for limit in limits)


def test_top_k_final_caps_results():
    qdrant = _FakeQdrant()
    for i in range(20):
        qdrant.add(f"m{i}", _payload(f"m{i}", "alice", f"fact {i}"))
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        top_k_qdrant=30,
        top_k_final=3,
    )
    results = retriever.retrieve("fact", "alice", k=10, enable_reranking=False)
    assert len(results) == 3


def test_batch_duplicate_detection_uses_single_batched_ann_call():
    class BatchDedupQdrant:
        collection_facts = "facts"
        collection_prefs = "prefs"

        def __init__(self):
            self.batch_calls = 0
            self.single_calls = 0
            self.payloads = {
                "existing": {
                    "id": "existing",
                    "text": "same memory",
                    "user_id": "alice",
                    "type": "fact",
                    "tags": [],
                    "metadata": {},
                    "importance": 5.0,
                    "session_id": None,
                    "is_deleted": False,
                    "is_archived": False,
                }
            }

        def search_batch(self, collection_name, vectors, limit=10, filters=None):
            self.batch_calls += 1
            return [
                [{"id": "existing", "score": 1.0, "payload": self.payloads["existing"]}]
                for _ in vectors
            ]

        def search(self, collection_name, vector, limit=10, filters=None):
            self.single_calls += 1
            return []

    qdrant = BatchDedupQdrant()
    dedup = MemoryDeduplicator(qdrant, _StubEmbedder(), _RecordingReranker())
    memories = [
        Memory(text="same memory", user_id="alice", type="fact"),
        Memory(text="other memory", user_id="alice", type="fact"),
    ]
    vectors = [np.array([0.1, 0.2]), np.array([0.2, 0.1])]
    outcomes = dedup.check_duplicates_batch(memories, vectors)
    assert qdrant.batch_calls == 1 and qdrant.single_calls == 0
    assert outcomes[memories[0].id] == ("skip", ["existing"])
    assert outcomes[memories[1].id] == ("store", [])


def test_durable_cache_generation_invalidates_restarted_index():
    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "initial wording"))
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_backend="fts5" if fts5_available() else "rank-bm25",
    )
    retriever.rebuild_bm25("alice", write_version=1.0)
    assert retriever.needs_bm25_rebuild("alice", 1.0) is False
    # A different process updates the text; the durable generation advances.
    qdrant.points[0]["payload"]["text"] = "updated wording zebra"
    assert retriever.needs_bm25_rebuild("alice", 2.0) is True
    retriever.rebuild_bm25("alice", write_version=2.0)
    hits = retriever.retrieve(
        "zebra", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in hits] == ["m1"]
    stale = retriever.retrieve(
        "initial", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert stale == []


def test_incremental_corpus_update_and_remove_avoid_rebuild():
    qdrant = _FakeQdrant()
    qdrant.add("m1", _payload("m1", "alice", "first phrasing"))
    qdrant.add("m2", _payload("m2", "alice", "second phrasing"))
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_backend="fts5" if fts5_available() else "rank-bm25",
    )
    retriever.rebuild_bm25("alice", write_version=1.0)
    scrolls = len(qdrant.scroll_calls)
    retriever.update_in_corpus("m1", "revised compass", "facts", user_id="alice")
    retriever.remove_from_corpus(["m2"], "facts", user_id="alice")
    assert len(qdrant.scroll_calls) == scrolls
    assert [
        hit.memory.id
        for hit in retriever.retrieve(
            "compass", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
        )
    ] == ["m1"]
    assert (
        retriever.retrieve(
            "second", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
        )
        == []
    )


def test_concurrent_tenant_queries_keep_caches_consistent():
    from concurrent.futures import ThreadPoolExecutor

    qdrant = _FakeQdrant()
    for tenant in ("alice", "bob"):
        for i in range(5):
            qdrant.add(
                f"{tenant}{i}",
                _payload(f"{tenant}{i}", tenant, f"{tenant} subject {i}"),
            )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        bm25_backend="fts5" if fts5_available() else "rank-bm25",
        search_workers=2,
    )

    def worker(i: int):
        tenant = "alice" if i % 2 == 0 else "bob"
        hits = retriever.retrieve(
            f"{tenant} subject",
            tenant,
            k=3,
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        return tenant, [hit.memory.id for hit in hits]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(32)))
    for tenant, ids in results:
        assert ids
        assert all(doc_id.startswith(tenant) for doc_id in ids)
    assert set(retriever._bm25_cache) == {"alice", "bob"}


def test_reranker_is_lazy_batched_and_concurrency_bounded(monkeypatch):
    import hippocampai.retrieval.rerank as rerank_module
    from hippocampai.retrieval.rerank import Reranker

    loads = {"count": 0}
    predict_calls: list[dict] = []
    state = {"active": 0, "max_active": 0}
    lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    class FakeModel:
        def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=False):
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            predict_calls.append({"pairs": pairs, "batch_size": batch_size})
            if len(predict_calls) == 1:
                started.set()
                release.wait(timeout=2.0)
            with lock:
                state["active"] -= 1
            return [float(len(pair[1])) for pair in pairs]

    def fake_load(cls, model_name, **kwargs):
        loads["count"] += 1
        return FakeModel()

    monkeypatch.setattr(rerank_module, "load_model_local_first", fake_load)
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())

    reranker = Reranker(model_name="fake-model", cache_ttl=0, batch_size=7, concurrency=1)
    assert loads["count"] == 0 and reranker._model is None
    first = reranker.rerank("q", [("a", "short", 1.0), ("b", "much longer", 0.9)], top_k=2)
    assert loads["count"] == 1
    assert predict_calls[0]["batch_size"] == 7
    assert [row[0] for row in first] == ["b", "a"]

    # With concurrency=1 a concurrent call waits for the active prediction.
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())
    runner = Reranker(
        model_name="fake-model-2",
        cache_ttl=0,
        batch_size=2,
        concurrency=1,
        queue_timeout_ms=30.0,
    )
    t1 = threading.Thread(target=lambda: runner.rerank("q", [("a", "one", 1.0)]))
    second_errors: list[BaseException] = []

    def second_call() -> None:
        try:
            runner.rerank("q", [("b", "two", 1.0)])
        except BaseException as exc:  # noqa: BLE001
            second_errors.append(exc)

    t2 = threading.Thread(target=second_call)
    predict_calls.clear()
    t1.start()
    assert started.wait(timeout=2.0)
    t2.start()
    t2.join(timeout=2.0)
    assert state["max_active"] == 1
    assert len(second_errors) == 1
    assert isinstance(second_errors[0], TimeoutError)
    release.set()
    t1.join(timeout=2.0)
    assert state["max_active"] == 1
    assert runner.stats()["timeouts"] >= 1


class _NoCache:
    def get(self, key):
        return None

    def set(self, key, value):
        return None


def test_engine_settings_expose_phase29_controls():
    from types import SimpleNamespace

    from hippocampai.core.contracts import EngineSettings

    config = SimpleNamespace(
        top_k_qdrant=120,
        top_k_final=15,
        rrf_k=40,
        retrieval_max_per_session=2,
        retrieval_max_per_type=3,
        rerank_max_candidates=25,
        bm25_max_tenants=4,
        bm25_rebuild_page_size=200,
        retrieval_search_workers=3,
        retrieval_profile="fast",
        bm25_backend="fts5",
        bm25_max_bytes=2048,
        bm25_max_documents=500,
        enable_graph_retrieval=True,
        graph_retrieval_max_depth=2,
        enable_mutation_coordination=True,
        enable_reranking=False,
        rerank_batch_size=8,
        rerank_concurrency=2,
        rerank_device="cpu",
        max_concurrent_ingestions=12,
        redis_cache_ttl=30,
        enable_truth_maintenance=True,
        get_weights=lambda: None,
        get_half_lives=lambda: None,
    )
    settings = EngineSettings.from_config(config)
    kwargs = settings.service_kwargs()
    assert kwargs["bm25_backend"] == "fts5"
    assert kwargs["profile"] == "fast"
    assert kwargs["enable_reranking"] is False
    assert kwargs["bm25_max_bytes"] == 2048
    assert kwargs["bm25_max_documents"] == 500
    assert kwargs["max_concurrent_ingestions"] == 12
    assert settings.retrieval.retriever_kwargs()["profile"] == "fast"
    assert settings.retrieval.retriever_kwargs()["bm25_backend"] == "fts5"


def test_service_visibility_uses_candidate_scoped_lookups():
    from hippocampai.services.memory_service import MemoryManagementService

    class Store:
        def __init__(self):
            self.among_calls = []

        def get_tombstoned_ids_among(self, ids, user_id=None):
            self.among_calls.append((list(ids), user_id))
            return {"m2"}

        def get_tombstone_ids(self, user_id=None):
            raise AssertionError("full tombstone scan is forbidden during recall")

    class Truth:
        def get_inactive_ids_among(self, ids):
            return {"m3"}

        def get_inactive_memory_ids(self, user_id):
            raise AssertionError("full inactive scan is forbidden during recall")

    service = MemoryManagementService.__new__(MemoryManagementService)
    service.mutation_coordinator = type("Coordinator", (), {"store": Store()})()
    service.truth_maintenance = Truth()
    excluded = service._visibility_excluded_ids("u1", ["m1", "m2", "m3", "m4"])
    assert excluded == {"m2", "m3"}
    assert service.mutation_coordinator.store.among_calls == [(["m1", "m2", "m3", "m4"], "u1")]
