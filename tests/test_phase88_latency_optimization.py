"""Phase 88 latency-optimization contract tests."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn

from hippocampai.embed import embedder as embedder_module
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult
from hippocampai.models.search import SearchMode
from hippocampai.retrieval import rerank as rerank_module
from hippocampai.retrieval.lexical_store import PersistentLexicalStore
from hippocampai.retrieval.rerank import Reranker
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


def _payload(doc_id: str, user_id: str, text: str, **extra):
    base = {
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
    base.update(extra)
    return base


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, rows):
        self.rows = rows
        self.many_calls: list[list[str]] = []

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        return [
            {"id": row["id"], "score": row["score"], "payload": row["payload"]}
            for row in self.rows
            if row["collection"] == collection_name
        ][:limit]

    def get_many(self, collection_name, ids):
        self.many_calls.append(list(ids))
        wanted = set(ids)
        return [
            {"id": row["id"], "payload": row["payload"]}
            for row in self.rows
            if row["collection"] == collection_name and row["id"] in wanted
        ]

    def is_collection_empty(self, collection_name):
        return False


class _Embedder:
    def __init__(self, vector=None):
        self.vector = np.asarray(vector or [0.5, 0.5], dtype=np.float32)
        self.calls = 0
        self.batch_calls = 0
        self.single_calls = 0

    def encode_single(self, text):
        self.calls += 1
        self.single_calls += 1
        return self.vector

    def encode(self, texts):
        self.calls += len(texts)
        self.batch_calls += 1
        return np.stack([self.vector for _ in texts])


class _RecordingReranker:
    def __init__(self):
        self.calls = 0

    def rerank_with_budget(self, query, candidates, top_k=20, **kwargs):
        self.calls += 1
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]

    def rerank(self, query, candidates, top_k=20):
        self.calls += 1
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]


def test_lexical_store_deferred_search_returns_rankings_without_payloads(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"), cache_kib=256)
    store.upsert_many(
        "alice",
        "facts",
        [
            ("a1", "Alice bought a brass telescope in Lisbon", _payload("a1", "alice", "x")),
            ("a2", "Bob likes hiking in the mountains", _payload("a2", "alice", "x")),
            ("a3", "Meeting reference ORDER-123-ABC confirmed", _payload("a3", "alice", "x")),
        ],
    )
    eager = store.search("alice", "facts", "where is ORDER-123-ABC telescope", top_k=10)
    deferred = store.search(
        "alice",
        "facts",
        "where is ORDER-123-ABC telescope",
        top_k=10,
        include_payload=False,
    )
    assert [row["doc_id"] for row in deferred] == [row["doc_id"] for row in eager]
    assert [row["score"] for row in deferred] == [row["score"] for row in eager]
    assert all(row["payload"] is None and row["text"] == "" for row in deferred)
    assert any(row["exact"] > 0 for row in deferred)


def test_retriever_deferred_hydration_bounds_payload_fetch_and_preserves_results(tmp_path):
    db_path = str(tmp_path / "lexical.db")
    store = PersistentLexicalStore(db_path, cache_kib=256)
    rows = []
    docs = []
    for i in range(30):
        doc_id = f"doc-{i}"
        text = f"Alice discussed telescope topic number {i} in detail"
        payload = _payload(doc_id, "alice", text)
        rows.append({"id": doc_id, "score": 1.0 - i / 100.0, "collection": "facts", "payload": payload})
        docs.append((doc_id, text, payload))
    store.upsert_many("alice", "facts", docs)
    qdrant = _FakeQdrant(rows)
    fetch_sizes: list[int] = []
    original_get_payload_many = store.get_payload_many

    def recording_get_payload_many(user_id, collection, doc_ids):
        fetch_sizes.append(len(doc_ids))
        return original_get_payload_many(user_id, collection, doc_ids)

    store.get_payload_many = recording_get_payload_many  # type: ignore[method-assign]
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
    )
    retriever._lexical_store = store
    results = retriever._search_collection(
        "facts",
        "Alice telescope",
        [0.5, 0.5],
        {"user_id": "alice"},
        SearchMode.HYBRID,
        candidate_limit=30,
        identifiers=[],
        hydrate_limit=5,
    )
    assert len(results) == 5
    assert fetch_sizes == [5]
    assert all(candidate["payload"]["user_id"] == "alice" for _id, candidate in results)


def test_retriever_precomputed_deferred_lexical_skips_duplicate_lexical_search(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"), cache_kib=256)
    text = "Alice bought a brass telescope in Lisbon"
    store.upsert_many(
        "alice", "facts", [("a1", text, _payload("a1", "alice", text))]
    )
    qdrant = _FakeQdrant(
        [{"id": "a1", "score": 0.9, "collection": "facts", "payload": _payload("a1", "alice", text)}]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
    )
    retriever._lexical_store = store
    search_calls = 0
    original_search = store.search

    def counting_search(*args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        return original_search(*args, **kwargs)

    store.search = counting_search  # type: ignore[method-assign]
    precomputed = retriever._precompute_deferred_lexical(
        "facts", "Alice telescope", [], {"user_id": "alice"}, 10
    )
    assert precomputed is not None
    assert search_calls == 1
    results = retriever._search_collection(
        "facts",
        "Alice telescope",
        [0.5, 0.5],
        {"user_id": "alice"},
        SearchMode.HYBRID,
        candidate_limit=10,
        identifiers=[],
        hydrate_limit=10,
        deferred_lexical_precomputed=precomputed,
    )
    assert results and results[0][0] == "a1"
    assert search_calls == 1


def test_retriever_batches_subquery_embeddings_in_one_encode_call(tmp_path):
    qdrant = _FakeQdrant([])
    embedder = _Embedder()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=embedder,
        reranker=_RecordingReranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
    )
    plan = SimpleNamespace(
        multi_hop=True,
        aggregation=False,
        comparison=False,
        entities=["alice"],
        has_pronouns=False,
        knowledge_update=False,
        subqueries=["what did alice buy and where did bob travel", "what did alice buy", "where did bob travel"],
        facet_queries=[],
        lexical_query="what did alice buy and where did bob travel",
        scoring_temporal_terms=[],
    )
    candidates = [("a1", {"id": "a1", "payload": _payload("a1", "alice", "Alice bought a telescope"), "score": 0.5})]
    retriever._expand_multihop_candidates(
        candidates,
        plan,
        "what did alice buy and where did bob travel",
        {"user_id": "alice"},
        SearchMode.HYBRID,
        ["facts"],
        20,
        [],
        {},
        hydrate_limit=10,
    )
    # Main query embedding happens in retrieve(), not here: all first-hop
    # variant texts are encoded in one batched encode() call.
    assert embedder.batch_calls == 1
    assert embedder.single_calls == 0
    assert embedder.calls >= 2


def test_embedder_fast_path_skips_non_sentence_transformer_models(monkeypatch):
    class _FakeModel:
        max_seq_length = 128

        def __init__(self):
            self.single_calls = 0

        def encode(self, texts, **kwargs):
            self.single_calls += 1
            return np.zeros((len(texts), 4), dtype=np.float32)

    fake = _FakeModel()
    monkeypatch.setattr(
        embedder_module, "load_model_local_first", lambda *args, **kwargs: fake
    )
    embedder = embedder_module.Embedder(
        model_name="fake-local-model", max_seq_length=128, device="cpu"
    )
    vector = embedder.encode_single("hello")
    assert vector.shape == (4,)
    assert embedder._fast_single_path is None
    assert fake.single_calls == 1


def test_reranker_fast_path_falls_back_for_mock_models(monkeypatch):
    reranker = Reranker(model_name="fake", cache_ttl=0, device="cpu")
    mock_model = MagicMock()
    mock_model.predict.return_value = np.asarray([0.25, -0.5], dtype=np.float32)
    reranker.model = mock_model
    scores = reranker._predict_in_worker([["q", "d1"], ["q", "d2"]])
    assert scores == [0.25, -0.5]
    assert reranker._fast_path is None
    mock_model.predict.assert_called_once()


def test_qdrant_schema_indexes_nested_lifecycle_payload_fields(monkeypatch):
    api = MagicMock()
    api.get_collection.return_value = SimpleNamespace(status="green")
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: api
    )
    QdrantStore(collection_facts="facts", collection_prefs="prefs", dimension=2)
    indexed = {
        call.kwargs.get("field_name") for call in api.create_payload_index.call_args_list
    }
    assert {
        "metadata.retracted",
        "metadata.quarantined",
        "metadata.trust.quarantined",
        "metadata.lineage_invalid",
        "metadata.lineage_status",
    } <= indexed


def test_sync_query_cache_is_version_and_tenant_scoped():
    from datetime import datetime, timezone

    from hippocampai.client import MemoryClient

    client = MemoryClient.__new__(MemoryClient)
    client.config = SimpleNamespace(
        get_weights=lambda: {"sim": 1.0},
        enable_reranking=True,
        local_cache_max_entries=100,
        collection_facts="facts",
        collection_prefs="prefs",
    )
    client.retriever = SimpleNamespace(profile="balanced")
    client._query_result_cache = __import__("collections").OrderedDict()
    client._query_result_cache_lock = __import__("threading").RLock()
    client._query_result_cache_max = 8
    client._query_result_cache_ttl = 60.0
    client._visibility_excluded_ids = lambda user_id, ids: set()
    now = datetime.now(timezone.utc)
    payload = {
        "id": "m1",
        "user_id": "alice",
        "text": "Alice likes tea",
        "type": "fact",
        "session_id": None,
        "updated_at": now.isoformat(),
        "expires_at": None,
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }
    client.qdrant = SimpleNamespace(
        get_many=lambda collection, ids: [
            {"id": doc_id, "payload": dict(payload)} for doc_id in ids if doc_id == "m1"
        ]
    )
    result = RetrievalResult(
        memory=Memory(
            id="m1",
            text="Alice likes tea",
            user_id="alice",
            type=MemoryType.FACT,
            importance=5,
            confidence=0.9,
            tags=[],
            created_at=now,
            updated_at=now,
        ),
        score=0.9,
        breakdown={"final": 0.9},
    )
    key_v1 = client._sync_query_cache_key("tea", "alice", None, 5, None, 1.0)
    key_v2 = client._sync_query_cache_key("tea", "alice", None, 5, None, 2.0)
    other_tenant = client._sync_query_cache_key("tea", "bob", None, 5, None, 1.0)
    assert key_v1 and key_v2 and other_tenant
    assert key_v1 != key_v2 and key_v1 != other_tenant
    assert client._sync_query_cache_key("tea", "alice", None, 5, None, 0.0) is None
    client._sync_query_cache_set(key_v1, [result], version=1.0)
    cached = client._sync_query_cache_get(key_v1, user_id="alice")
    assert cached is not None and cached[0].memory.id == "m1"
    assert client._sync_query_cache_get(key_v1, user_id="bob") is None
    # Expired entries are evicted on access.
    client._query_result_cache[key_v1] = (time.monotonic() - 1.0, [])
    assert client._sync_query_cache_get(key_v1, user_id="alice") is None


def test_embedder_fast_single_path_matches_expected_cls_normalization(monkeypatch):
    class Normalize:
        pass

    class _Inner(nn.Module):
        def forward(
            self,
            input_ids,
            attention_mask=None,
            token_type_ids=None,
            return_dict=True,
        ):
            hidden = torch.stack(
                [input_ids.float(), input_ids.float() * 2.0], dim=-1
            )
            return SimpleNamespace(last_hidden_state=hidden)

    class _Tokenizer:
        model_max_length = 16

        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is True
            ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "token_type_ids": torch.zeros_like(ids),
            }

    class _FakeSentenceTransformer:
        __module__ = "sentence_transformers.fake"

        def __init__(self):
            self.max_seq_length = 16
            self.tokenizer = _Tokenizer()
            self.modules = [
                ("0", SimpleNamespace(model=_Inner())),
                ("1", SimpleNamespace(pooling_mode="cls")),
                ("2", Normalize()),
            ]

        def named_children(self):
            return list(self.modules)

        def encode(self, texts, **kwargs):
            raise AssertionError("fast path should avoid encode()")

    monkeypatch.setattr(embedder_module, "SentenceTransformer", _FakeSentenceTransformer)
    monkeypatch.setattr(
        embedder_module,
        "load_model_local_first",
        lambda *args, **kwargs: _FakeSentenceTransformer(),
    )
    embedder = embedder_module.Embedder(
        model_name="fake-fast-model", max_seq_length=16, device="cpu"
    )
    vector = embedder.encode_single("hello")
    expected = np.array([1.0, 2.0], dtype=np.float32) / np.sqrt(5.0)
    assert embedder._fast_single_path is not None
    assert np.allclose(vector, expected, atol=1e-6)
    assert np.isclose(float(np.linalg.norm(vector)), 1.0, atol=1e-6)


def test_reranker_fast_path_matches_logits_without_predict(monkeypatch):
    class _Inner(nn.Module):
        def forward(self, input_ids, attention_mask=None, return_dict=True):
            score = input_ids.float().sum(dim=1, keepdim=True)
            return SimpleNamespace(logits=score)

    class _Tokenizer:
        model_max_length = 16

        def __call__(self, pairs, **kwargs):
            ids = torch.tensor(
                [[index + 1, 2] for index, _ in enumerate(pairs)], dtype=torch.long
            )
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class _FakeCrossEncoder:
        __module__ = "sentence_transformers.cross_encoder.fake"

        def __init__(self):
            self.tokenizer = _Tokenizer()
            self.num_labels = 1
            self.activation_fn = None
            self.module_kwargs = None
            self._compiled_call_impl = None
            self.children_map = [
                ("0", SimpleNamespace(model=_Inner(), max_seq_length=16))
            ]

        def named_children(self):
            return list(self.children_map)

        def predict(self, pairs, **kwargs):
            raise AssertionError("fast path should avoid CrossEncoder.predict")

    monkeypatch.setattr(rerank_module, "CrossEncoder", _FakeCrossEncoder)
    reranker = Reranker(model_name="fake-fast-rerank", cache_ttl=0, device="cpu")
    reranker.model = _FakeCrossEncoder()
    scores = reranker._predict_in_worker([["q1", "d1"], ["q2", "d2"]])
    # input_ids sums: row0 [1,2] -> 3.0, row1 [2,2] -> 4.0
    assert scores == [3.0, 4.0]
    assert reranker._fast_path is not None


def test_sync_query_cache_avoids_duplicate_retrieval_and_invalidates_on_write_version():
    from hippocampai.client import MemoryClient

    client = MemoryClient.__new__(MemoryClient)
    client.config = SimpleNamespace(
        get_weights=lambda: {"sim": 1.0},
        enable_reranking=True,
        enable_prospective_memory=False,
        local_cache_max_entries=100,
        collection_facts="facts",
        collection_prefs="prefs",
    )
    client.retriever = SimpleNamespace(
        profile="balanced",
        needs_bm25_rebuild=lambda user_id, version: False,
        retrieve=lambda **kwargs: list(retrieved_results),
    )
    client._query_result_cache = __import__("collections").OrderedDict()
    client._query_result_cache_lock = __import__("threading").RLock()
    client._query_result_cache_max = 8
    client._query_result_cache_ttl = 60.0
    client._visibility_excluded_ids = lambda user_id, ids: set()
    client.telemetry = SimpleNamespace(
        start_trace=lambda **kwargs: "trace",
        add_event=lambda *args, **kwargs: None,
        end_trace=lambda *args, **kwargs: None,
        enabled=False,
    )
    now = Memory.model_fields["created_at"].default_factory()
    retrieved_results = [
        RetrievalResult(
            memory=Memory(
                id="m1",
                text="Alice likes tea",
                user_id="alice",
                type=MemoryType.FACT,
                importance=5,
                confidence=0.9,
                tags=[],
                created_at=now,
                updated_at=now,
            ),
            score=0.9,
            breakdown={"final": 0.9},
        )
    ]
    live_payload = {
        "id": "m1",
        "user_id": "alice",
        "text": "Alice likes tea",
        "type": "fact",
        "session_id": None,
        "updated_at": now.isoformat(),
        "expires_at": None,
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }
    client.qdrant = SimpleNamespace(
        get_many=lambda collection, ids: [
            {"id": doc_id, "payload": dict(live_payload)}
            for doc_id in ids
            if doc_id == "m1"
        ]
    )
    version = {"value": 1.0}
    store = SimpleNamespace(get_user_write_version=lambda user_id: version["value"])
    client.mutation_coordinator = SimpleNamespace(store=store)
    retriever_calls = 0
    original_retrieve = client.retriever.retrieve

    def counting_retrieve(**kwargs):
        nonlocal retriever_calls
        retriever_calls += 1
        return original_retrieve(**kwargs)

    client.retriever.retrieve = counting_retrieve
    client.graph_retriever = None
    first = client.recall("tea", "alice", k=5)
    second = client.recall("tea", "alice", k=5)
    assert retriever_calls == 1
    assert len(first) == len(second) == 1
    version["value"] = 2.0
    third = client.recall("tea", "alice", k=5)
    assert retriever_calls == 2
    assert third[0].memory.id == "m1"
