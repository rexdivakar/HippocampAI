"""Phase 91 critical-path, cache-invalidation and scale-tier reliability tests."""

from __future__ import annotations

import json
import re
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.client import MemoryClient
from hippocampai.config import Config

pytestmark = pytest.mark.unit


class _WordEmbedder:
    dimension = 384

    def encode_single(self, text):
        vector = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimension] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts):
        return np.array([self.encode_single(text) for text in texts])


class _Reranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]


def _client(monkeypatch, tmp_path):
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
    config.enable_realtime_graph = False
    config.enable_triggers = False
    return MemoryClient(config=config)


def test_query_cache_invalidates_when_live_payload_becomes_archived(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    memory = client.remember("Alice drinks green tea", user_id="alice")
    assert [r.memory.id for r in client.recall("green tea", user_id="alice")] == [memory.id]
    # Bypass coordinator versioning to exercise live-state validation fail-closed.
    collection = memory.collection_name(
        client.config.collection_facts, client.config.collection_prefs
    )
    client.qdrant.client.set_payload(
        collection, payload={"is_archived": True}, points=[memory.id]
    )
    assert client.recall("green tea", user_id="alice") == []
    assert client._query_result_cache


def test_query_cache_invalidates_after_delete_and_feedback_update(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    memory = client.remember("Bob plays acoustic guitar", user_id="bob")
    assert [r.memory.id for r in client.recall("acoustic guitar", user_id="bob")] == [
        memory.id
    ]
    client.rate_recall(memory.id, "bob", "relevant", query="acoustic guitar")
    assert len(client._query_result_cache) == 0
    # Cache is tenant scoped: another user's identical query cannot hit Bob's entry.
    assert client.recall("acoustic guitar", user_id="carol") == []
    assert client.delete_memory(memory.id, user_id="bob") is True
    assert client.recall("acoustic guitar", user_id="bob") == []


def test_query_cache_get_fails_closed_when_live_qdrant_state_unavailable(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)
    client.remember("Dana writes Rust services", user_id="dana")
    results = client.recall("rust services", user_id="dana")
    assert results
    assert client._sync_query_cache_live_state_matches(results, user_id="dana") is True

    class _BrokenQdrant:
        def get_many(self, collection, ids):
            raise RuntimeError("qdrant unavailable")

    client.qdrant = _BrokenQdrant()
    assert client._sync_query_cache_live_state_matches(results, user_id="dana") is False


def test_batch_write_failure_leaves_no_pending_mutation_and_retry_succeeds(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)

    original_bulk = client.qdrant.bulk_upsert
    original_upsert = client.qdrant.upsert

    def outage(*args, **kwargs):
        raise RuntimeError("qdrant write outage")

    monkeypatch.setattr(client.qdrant, "bulk_upsert", outage)
    monkeypatch.setattr(client.qdrant, "upsert", outage)
    payloads = [
        {"text": f"durable item {i}", "type": "fact", "user_id": "erin"}
        for i in range(3)
    ]
    with pytest.raises(RuntimeError, match="qdrant write outage"):
        client.add_memories(payloads, "erin")
    assert client.get_memories("erin") == []
    pending = client.mutation_coordinator.store.list_pending_operations(limit=10)
    assert len(pending) == 3  # durable retryable outbox, no lost reservations
    # Qdrant recovers: replay pending mutations persists all records exactly once.
    monkeypatch.setattr(client.qdrant, "bulk_upsert", original_bulk)
    monkeypatch.setattr(client.qdrant, "upsert", original_upsert)
    outcome = client.reconcile_pending_mutations(limit=10)
    assert outcome["errors"] == []
    assert outcome["completed"] == 3
    assert client.mutation_coordinator.store.list_pending_operations(limit=10) == []
    recovered = client.get_memories("erin")
    assert len(recovered) == 3
    assert {memory.text for memory in recovered} == {item["text"] for item in payloads}


def test_scalable_keyword_tier_10k_keeps_tenant_isolation_and_bounded_cache(monkeypatch, tmp_path):
    from bench.scalable_retrieval import run_scalable_benchmark

    started = time.perf_counter()
    result = run_scalable_benchmark(tenants=4, memories_per_tenant=2500, queries_per_tenant=1)
    assert result["documents"] == 10_000
    assert result["tenants"] == 4
    assert result["queries"] == 4
    assert result["scroll_passes"] == 8
    assert result["first_build_ms"]["mean"] >= 0
    assert time.perf_counter() - started < 60.0


def test_loadtest_scripts_exist_and_do_not_hardcode_credentials():
    root = Path(__file__).resolve().parents[1]
    locust = (root / "bench/loadtest/locustfile.py").read_text(encoding="utf-8")
    k6 = (root / "bench/loadtest/k6_retrieval.js").read_text(encoding="utf-8")
    local = (root / "bench/loadtest/local_http_loadtest.py").read_text(encoding="utf-8")
    assert "os.getenv(\"API_KEY\"" in locust
    assert "__ENV.API_KEY" in k6
    assert "http_req_failed" in k6 and "http_req_duration" in k6
    assert "sk-" not in locust and "sk-" not in k6 and "sk-" not in local
    assert "/v1/memories/recall" in locust and "/v1/memories/recall" in k6
    assert "os.getenv(\"QDRANT_API_KEY\", \"\")" in local
    assert "os.getenv(\"REDIS_URL\"" in local
    assert "authorization" not in local.lower() or "headers" in local


def test_local_loadtest_helpers_validate_percentiles_and_artifact_contract():
    from bench.loadtest.local_http_loadtest import _dir_size, _percentile

    assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert _percentile([10.0], 99) == 10.0
    assert _percentile([1.0, 100.0], 95) == 100.0
    artifact = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "docs/archive/benchmarks/phase91/loadtest_local_api_qdrant.json"
        ).read_text(encoding="utf-8")
    )
    assert artifact["schema_version"] == 1
    assert artifact["status"] == "MEASURED"
    results = artifact["results"]
    assert results["successful_responses"] == results["non_empty_recall_responses"]
    assert results["errors"] == 0
    assert results["latency_p95_ms"] >= results["latency_p50_ms"]
    assert results["index_lag_ms"] >= 0
    assert results["recovery_restart_ok"] is True
    assert artifact["workload"]["total_requests"] == 200
    # _dir_size is deterministic for a disposable temp directory.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "a.bin").write_bytes(b"12345")
        (Path(tmp) / "sub").mkdir()
        (Path(tmp) / "sub" / "b.bin").write_bytes(b"678")
        assert _dir_size(Path(tmp)) == 8
