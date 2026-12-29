"""Phase 90 ingestion/indexing bulk-write and recovery tests."""

from __future__ import annotations

import re
import zlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from bench.eval.harness import EvalHarness
from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.retrieval.lexical_store import PersistentLexicalStore

pytestmark = pytest.mark.unit


class _WordEmbedder:
    dimension = 384

    def __init__(self):
        self.encode_calls = 0

    def encode_single(self, text):
        vector = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimension] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts):
        self.encode_calls += 1
        return np.array([self.encode_single(text) for text in texts])


class _Reranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]


def _make_client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    embedder = _WordEmbedder()
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: embedder)
    monkeypatch.setattr("hippocampai.client.Reranker", _Reranker)
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.embed_dimension = 384
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "auth.db")
    config.enable_realtime_graph = True
    client = MemoryClient(config=config)
    return client, embedder


def test_harness_batch_context_token_count_matches_single_and_fallback():
    class _Tokenizer:
        def __init__(self):
            self.batch_calls = 0
            self.fail_batch = False

        def encode(self, text, add_special_tokens=False):
            return text.split()

        def __call__(self, texts, **kwargs):
            self.batch_calls += 1
            if self.fail_batch:
                raise RuntimeError("batch tokenize failed")
            return {"input_ids": [text.split() for text in texts]}

    tokenizer = _Tokenizer()
    harness = EvalHarness.__new__(EvalHarness)
    harness._tokenizer_resolved = True
    harness._tokenizer = tokenizer
    harness._context_counter_method = "answer_model_tokenizer"
    harness._tokenizer_model = "fake"
    texts = ["one two", "three four five", ""]
    expected = sum(harness._count_context_tokens(text) for text in texts)
    assert harness._count_context_tokens_batch(texts) == expected
    assert tokenizer.batch_calls == 1
    tokenizer.fail_batch = True
    assert harness._count_context_tokens_batch(texts) == expected
    # Configured answer tokenizer encode failures are explicit, not estimates.
    class _BrokenTokenizer:
        def encode(self, text, add_special_tokens=False):
            raise RuntimeError("encode failed")

        def __call__(self, texts, **kwargs):
            raise RuntimeError("batch failed")

    harness._tokenizer = _BrokenTokenizer()
    with pytest.raises(RuntimeError, match="answer tokenizer encode failed"):
        harness._count_context_tokens_batch(["x"])


def test_add_memories_embeds_once_overlaps_and_persists_ordered_records(monkeypatch, tmp_path):
    client, embedder = _make_client(monkeypatch, tmp_path)
    payloads = [
        {
            "text": f"batch record {i} about planning",
            "session_id": f"s{i % 2}",
            "type": "fact",
            "user_id": "alice",
        }
        for i in range(5)
    ]
    records = client.add_memories(payloads, "alice")
    assert len(records) == 5
    assert [record.text for record in records] == [item["text"] for item in payloads]
    assert embedder.encode_calls == 1
    points = client.qdrant.get_many(
        client.config.collection_facts, [record.id for record in records]
    )
    assert len(points) == 5
    assert {point["payload"]["text"] for point in points} == {
        item["text"] for item in payloads
    }
    assert all("hierarchy" in point["payload"] for point in points)
    committed = client.mutation_coordinator.store.get_committed_result(records[0].id)
    assert isinstance(committed, dict) and committed["text"] == payloads[0]["text"]
    assert "hierarchy" not in committed
    # Repeat request hits durable duplicate detection and returns existing IDs.
    repeated = client.add_memories(payloads, "alice")
    assert [record.id for record in repeated] == [record.id for record in records]
    assert len(
        client.qdrant.get_many(
            client.config.collection_facts, [record.id for record in records]
        )
    ) == 5


def test_add_memories_propagates_embedding_failure_without_partial_writes(monkeypatch, tmp_path):
    client, embedder = _make_client(monkeypatch, tmp_path)

    def failing_encode(texts):
        raise RuntimeError("embedding backend offline")

    monkeypatch.setattr(embedder, "encode", failing_encode)
    with pytest.raises(RuntimeError, match="embedding backend offline"):
        client.add_memories(
            [{"text": "should not persist", "type": "fact", "user_id": "alice"}], "alice"
        )
    assert client.get_memories("alice") == []


def test_add_memories_falls_back_to_per_item_upsert_and_completes_mutations(
    monkeypatch, tmp_path
):
    client, _embedder = _make_client(monkeypatch, tmp_path)
    bulk_calls = {"count": 0}
    original_bulk = client.qdrant.bulk_upsert

    def flaky_bulk(*args, **kwargs):
        bulk_calls["count"] += 1
        if bulk_calls["count"] == 1:
            raise RuntimeError("simulated transient bulk failure")
        return original_bulk(*args, **kwargs)

    monkeypatch.setattr(client.qdrant, "bulk_upsert", flaky_bulk)
    payloads = [
        {"text": f"fallback record {i}", "type": "fact", "user_id": "alice"}
        for i in range(3)
    ]
    records = client.add_memories(payloads, "alice")
    assert len(records) == 3
    assert bulk_calls["count"] >= 1
    assert len(client.get_memories("alice")) == 3
    # Every created mutation completed (no pending durable outbox rows).
    pending = client.mutation_coordinator.store.list_pending_operations(limit=10)
    assert pending == []


def test_lexical_store_bulk_upsert_fast_path_updates_duplicates_and_fallback(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"), cache_kib=256)
    store.mark_synced("alice", applied_version=1, initialized=True)
    docs = [
        (
            f"d{i}",
            f"Alice note bulk token{i} about telescope uniqueterm{i}",
            {
                "id": f"d{i}",
                "user_id": "alice",
                "session_id": "s1",
                "text": f"Alice note bulk token{i} about telescope uniqueterm{i}",
                "type": "fact",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
            },
        )
        for i in range(20)
    ]
    store.upsert_many("alice", "facts", docs)
    hits = store.search("alice", "facts", "telescope token19", top_k=5)
    assert hits and hits[0]["doc_id"] == "d19"
    assert hits[0]["payload"]["user_id"] == "alice"
    # Duplicate update inside one batch uses update semantics deterministically.
    update_payload = dict(docs[0][2], text="Alice updated telescope text")
    store.upsert_many(
        "alice",
        "facts",
        [("d0", "Alice updated telescope text", update_payload), docs[1]],
    )
    updated = store.search("alice", "facts", "updated telescope", top_k=5)
    assert updated and updated[0]["doc_id"] == "d0"
    assert updated[0]["text"] == "Alice updated telescope text"
    assert store.search("alice", "facts", "uniqueterm0", top_k=5) == []

    # Eviction-bound store falls back to bounded single-doc semantics.
    bounded = PersistentLexicalStore(
        str(tmp_path / "bounded.db"), max_documents=2, cache_kib=64
    )
    bounded.upsert_many("alice", "facts", docs[:3])
    remaining = bounded.list_documents("alice", "facts")
    assert len(remaining) == 2
    assert [doc_id for doc_id, _ in remaining] == ["d1", "d2"]
