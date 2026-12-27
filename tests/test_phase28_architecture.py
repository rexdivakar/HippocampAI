"""Phase 28 tests: canonical settings, append-only feedback, incremental TMS, adapter parity."""

from __future__ import annotations

import multiprocessing as mp
import re
import uuid
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel
from qdrant_client import QdrantClient

from hippocampai.api import async_app
from hippocampai.backends.local import LocalBackend
from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.consistency import LifecycleStateStore, MutationStore
from hippocampai.core.contracts import (
    EngineSettings,
    LifecycleRepository,
    MutationRepository,
    RetrievalSettings,
)
from hippocampai.feedback.feedback_manager import (
    FEEDBACK_EVENTS_NAMESPACE,
    FeedbackManager,
    FeedbackType,
)
from hippocampai.pipeline.truth_maintenance import TruthMaintenanceSystem
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit
DIMENSION = 384


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in _words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(_words(query)) & set(_words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


def _feedback_worker(db_path: str, barrier, queue, feedback_type: str) -> None:
    store = LifecycleStateStore(db_path)
    manager = FeedbackManager(state_store=store)
    barrier.wait()
    try:
        manager.record_feedback("shared-memory", "alice", FeedbackType(feedback_type), query="q")
        queue.put(("ok", feedback_type))
    except Exception as exc:  # noqa: BLE001
        queue.put((type(exc).__name__, str(exc)))


class TestAppendOnlyFeedback:
    def test_multiprocess_feedback_events_are_append_only_and_aggregated(self, tmp_path):
        db_path = str(tmp_path / "feedback.db")
        LifecycleStateStore(db_path)
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(4)
        queue = ctx.Queue()
        types = ["relevant", "relevant", "relevant", "partially_relevant"]
        workers = [
            ctx.Process(target=_feedback_worker, args=(db_path, barrier, queue, ft)) for ft in types
        ]
        for proc in workers:
            proc.start()
        results = [queue.get(timeout=30) for _ in workers]
        for proc in workers:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        assert all(result[0] == "ok" for result in results), results

        store = LifecycleStateStore(db_path)
        doc = store.get(FEEDBACK_EVENTS_NAMESPACE, "shared-memory")
        assert doc is not None and len(doc["events"]) == 4
        assert len({event["event_id"] for event in doc["events"]}) == 4
        assert store.get("feedback", "shared-memory") is None
        manager = FeedbackManager(state_store=store)
        assert len(manager.get_feedback_events("shared-memory", user_id="alice")) == 4
        assert manager.get_memory_feedback_score("shared-memory", user_id="alice") == pytest.approx(
            (1.0 + 1.0 + 1.0 + 0.6) / 4, rel=1e-6
        )
        stats = manager.get_user_feedback_stats("alice")
        assert stats["relevant"] == 3 and stats["partially_relevant"] == 1 and stats["total"] == 4

        # Remove scrubs both append-only and legacy feedback documents.
        store.put(
            "feedback",
            "legacy-memory",
            {
                "events": [
                    {
                        "memory_id": "legacy-memory",
                        "user_id": "alice",
                        "feedback_type": "relevant",
                        "score": 1.0,
                        "timestamp": "2026-01-01T00:00:00+00:00",
                    }
                ]
            },
        )
        assert manager.remove_memory("shared-memory") is True
        assert manager.remove_memory("legacy-memory") is True
        assert (
            FeedbackManager(state_store=LifecycleStateStore(db_path)).get_feedback_events(
                "shared-memory"
            )
            == []
        )


class CountingStateStore:
    """Wrap LifecycleStateStore to observe exact incremental TMS writes."""

    def __init__(self, path: str):
        self.inner = LifecycleStateStore(path)
        self.puts: list[tuple[str, str]] = []
        self.deletes: list[tuple[str, str]] = []

    def list(self, namespace: str, *, user_id=None):
        return self.inner.list(namespace, user_id=user_id)

    def get(self, namespace: str, key: str):
        return self.inner.get(namespace, key)

    def put(self, namespace: str, key: str, payload: dict, *, user_id=None):
        self.puts.append((namespace, key))
        return self.inner.put(namespace, key, payload, user_id=user_id)

    def delete(self, namespace: str, key: str) -> bool:
        self.deletes.append((namespace, key))
        return self.inner.delete(namespace, key)


class StubResolver:
    def detect_conflicts(self, new_memory, existing_memories, check_llm=False):
        return []


class StubConfig(BaseModel):
    tms_retraction_confidence_threshold: float = 0.3
    tms_contradiction_penalty: float = 0.5


class TestIncrementalTruthMaintenance:
    def test_incremental_persistence_writes_only_changed_beliefs(self, tmp_path):
        store = CountingStateStore(str(tmp_path / "tms.db"))
        tms = TruthMaintenanceSystem(StubResolver(), StubConfig(), state_store=store)
        first = tms.evaluate_belief("m1", "Alice likes tea", "alice", confidence=0.9)
        second = tms.evaluate_belief("m2", "Bob likes coffee", "bob", confidence=0.8)
        assert ("tms_belief", first.belief_id) in store.puts
        assert ("tms_belief", second.belief_id) in store.puts
        # Evaluating the second unrelated belief must not rewrite the first.
        second_writes = [key for namespace, key in store.puts if key == second.belief_id]
        assert len(second_writes) == 1  # only the newly evaluated belief was written

        store.puts.clear()
        updated = tms.update_memory_belief("m1", text="Alice prefers green tea")
        assert updated is not None
        assert [entry for entry in store.puts if entry[0] == "tms_belief"] == [
            ("tms_belief", first.belief_id)
        ]

        store.puts.clear()
        tms.revise_belief(first.belief_id, "retracted", reason="user correction")
        assert [entry for entry in store.puts if entry[0] == "tms_belief"] == [
            ("tms_belief", first.belief_id)
        ]

        store.deletes.clear()
        store.puts.clear()
        assert tms.forget_memory("m1") is True
        assert ("tms_belief", first.belief_id) in store.deletes
        # Unrelated belief was neither rewritten nor deleted.
        assert all(key != second.belief_id for _, key in store.puts)
        assert all(key != second.belief_id for _, key in store.deletes)

        reloaded = TruthMaintenanceSystem(
            StubResolver(), StubConfig(), state_store=LifecycleStateStore(str(tmp_path / "tms.db"))
        )
        assert reloaded.get_belief_by_memory("m1") is None
        assert reloaded.get_belief_by_memory("m2").text == "Bob likes coffee"


class TestCanonicalSettingsAndRepositoryContracts:
    def test_engine_settings_roundtrip_and_repository_protocols(self, tmp_path):
        config = Config(_env_file=None)
        config.top_k_qdrant = 37
        config.top_k_final = 13
        config.rrf_k = 19
        config.retrieval_max_per_session = 3
        config.retrieval_max_per_type = 4
        config.rerank_max_candidates = 21
        config.bm25_max_tenants = 7
        config.bm25_rebuild_page_size = 250
        config.retrieval_search_workers = 3
        config.enable_truth_maintenance = True
        config.enable_graph_retrieval = False
        config.enable_mutation_coordination = True
        config.redis_cache_ttl = 123
        settings = EngineSettings.from_config(config)
        assert settings.retrieval.top_k_qdrant == 37
        assert settings.retrieval.rrf_k == 19
        assert settings.enable_truth_maintenance is True
        assert settings.enable_graph_retrieval is False
        assert settings.query_cache_ttl == 123
        kwargs = settings.service_kwargs()
        assert kwargs["top_k_qdrant"] == 37 and kwargs["rrf_k"] == 19
        assert kwargs["top_k_final"] == 13
        assert kwargs["enable_truth_maintenance"] is True
        assert kwargs["enable_graph_retrieval"] is False
        assert kwargs["query_cache_ttl"] == 123

        retrieval = RetrievalSettings.from_config(config)
        assert retrieval.retriever_kwargs()["search_workers"] == 3

        store = MutationStore(str(tmp_path / "repositories.db"))
        lifecycle = LifecycleStateStore(str(tmp_path / "repositories.db"))
        assert isinstance(store, MutationRepository)
        assert isinstance(lifecycle, LifecycleRepository)

    def test_rest_builder_passes_canonical_settings(self, monkeypatch):
        config = Config(_env_file=None)
        config.top_k_qdrant = 41
        config.top_k_final = 17
        config.rrf_k = 23
        config.enable_truth_maintenance = True
        config.enable_graph_retrieval = True
        config.enable_mutation_coordination = True
        captured: dict[str, object] = {}

        def fake_service(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(kwargs=kwargs)

        monkeypatch.setattr(async_app, "MemoryManagementService", fake_service)
        result = async_app.build_engine_service(
            config,
            qdrant="q",
            embedder="e",
            reranker="r",
            redis_store="redis",
            llm=None,
            mutation_store="m",
            lifecycle_store="l",
        )
        assert result.kwargs["top_k_qdrant"] == 41
        assert result.kwargs["top_k_final"] == 17
        assert result.kwargs["rrf_k"] == 23
        assert result.kwargs["enable_truth_maintenance"] is True
        assert result.kwargs["enable_graph_retrieval"] is True
        assert result.kwargs["query_cache_ttl"] == config.redis_cache_ttl
        assert captured["weights"] == config.get_weights()

    @pytest.mark.asyncio
    async def test_service_and_sdk_honor_identical_retrieval_and_lifecycle_settings(
        self, monkeypatch, tmp_path
    ):
        shared_client = QdrantClient(":memory:")
        monkeypatch.setattr(
            "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared_client
        )
        monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
        monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
        token = uuid.uuid4().hex[:8]
        config = Config(_env_file=None)
        config.llm_provider = "none"
        config.allow_cloud = False
        config.embed_dimension = DIMENSION
        config.collection_facts = f"parity_facts_{token}"
        config.collection_prefs = f"parity_prefs_{token}"
        config.collection_sessions = f"parity_sessions_{token}"
        config.top_k_qdrant = 37
        config.top_k_final = 13
        config.rrf_k = 19
        config.enable_truth_maintenance = False
        config.enable_graph_retrieval = True
        config.graph_retrieval_max_depth = 3
        config.sqlite_path = str(tmp_path / "parity.db")
        config.jobs_sqlite_path = str(tmp_path / "parity_jobs.db")
        config.enable_scheduler = False
        config.enable_triggers = False
        config.enable_conflict_resolution = False

        client = MemoryClient(config=config, enable_telemetry=False)
        assert client.retriever.top_k_qdrant == 37
        assert client.retriever.top_k_final == 13
        assert client.retriever.rrf_k == 19
        assert client.truth_maintenance is None
        assert client.retriever.graph_retriever is not None

        qdrant = QdrantStore(
            url="http://127.0.0.1:6333",
            api_key="local-test-key",
            collection_facts=config.collection_facts,
            collection_prefs=config.collection_prefs,
            dimension=DIMENSION,
        )
        settings = EngineSettings.from_config(config)
        service = MemoryManagementService(
            qdrant_store=qdrant,
            embedder=WordEmbedder(),
            reranker=WordReranker(),
            redis_store=LocalMemoryKVStore(),
            mutation_store=MutationStore(config.sqlite_path),
            lifecycle_store=LifecycleStateStore(config.sqlite_path),
            **{
                **settings.service_kwargs(),
                "enable_truth_maintenance": False,
                "enable_graph_retrieval": True,
            },
        )
        assert service.retriever.top_k_qdrant == 37
        assert service.retriever.top_k_final == 13
        assert service.retriever.rrf_k == 19
        assert service.truth_maintenance is None
        assert service.graph_retriever is not None

        # Both interfaces store into the same tenant collections and retrieve each other's records.
        created = client.remember("Alice works in Austin", user_id="alice", type="fact")
        recalled = await service.recall_memories("Where does Alice work?", user_id="alice", k=5)
        assert any(result.memory.id == created.id for result in recalled)
        service_created = await service.create_memory(
            text="Alice prefers Python programming", user_id="alice", memory_type="preference"
        )
        client_results = client.recall("What does Alice prefer?", user_id="alice", k=5)
        assert any(result.memory.id == service_created.id for result in client_results)

    def test_local_backend_alias_and_forgetting_delegation(self, monkeypatch, tmp_path):
        shared_client = QdrantClient(":memory:")
        monkeypatch.setattr(
            "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared_client
        )
        monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
        monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
        config = Config(_env_file=None)
        config.llm_provider = "none"
        config.allow_cloud = False
        config.embed_dimension = DIMENSION
        config.collection_facts = "backend_facts"
        config.collection_prefs = "backend_prefs"
        config.collection_sessions = "backend_sessions"
        config.sqlite_path = str(tmp_path / "backend.db")
        config.enable_scheduler = False
        config.enable_triggers = False
        config.enable_conflict_resolution = False
        client = MemoryClient(config=config, enable_telemetry=False)
        backend = LocalBackend.__new__(LocalBackend)
        backend._client = client
        backend._qdrant_url = config.qdrant_url
        memories = backend.batch_create_memories(
            [{"text": "Backend memory one", "user_id": "alice", "type": "fact"}]
        )
        assert len(memories) == 1
        assert backend.soft_delete_memory(memories[0].id, "alice") is True
        assert backend.get_memory(memories[0].id) is None
        assert backend.restore_soft_deleted_memory(memories[0].id, "alice") is True
        assert backend.get_memory(memories[0].id).text == "Backend memory one"
        assert backend.forget_memory(memories[0].id, user_id="alice", purge_snapshots=False)
        assert backend.get_memory(memories[0].id) is None
