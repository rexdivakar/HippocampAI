"""Phase 20 tests: shadow embedding migration and procedural trust gates."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from hippocampai.embed.migration import (
    EmbeddingMigrationManager,
    MigrationStatus,
)
from hippocampai.procedural.procedural_memory import (
    ProceduralMemoryManager,
    ProceduralRule,
)

pytestmark = pytest.mark.unit


class _FakeMigrationQdrant:
    def __init__(self) -> None:
        self.collection_facts = "facts"
        self.collection_prefs = "prefs"
        self.collections: dict[str, int] = {}
        self.points: dict[str, dict[str, dict[str, Any]]] = {"facts": {}, "prefs": {}}
        self.deleted: list[str] = []

    def ensure_collection(self, name: str, vector_size: int | None = None, **_: Any) -> None:
        self.collections[name] = int(vector_size or 0)
        self.points.setdefault(name, {})

    def scroll_all(
        self, collection_name: str, page_size: int = 1000, **_: Any
    ) -> list[dict[str, Any]]:
        return [
            {"id": doc_id, "payload": payload}
            for doc_id, payload in self.points.get(collection_name, {}).items()
        ]

    def scroll(self, collection_name: str, limit: int = 10, **_: Any) -> list[dict[str, Any]]:
        return self.scroll_all(collection_name)[:limit]

    def bulk_upsert(
        self,
        collection_name: str,
        ids: list[str],
        vectors: list[Any],
        payloads: list[dict[str, Any]],
    ) -> None:
        target = self.points.setdefault(collection_name, {})
        for doc_id, payload in zip(ids, payloads):
            target[doc_id] = dict(payload)

    def delete_collection(self, name: str) -> bool:
        self.deleted.append(name)
        self.points.pop(name, None)
        self.collections.pop(name, None)
        return True


class _FakeEmbedder:
    def __init__(
        self,
        model_name: str = "old-model",
        batch_size: int = 32,
        quantized: bool = False,
        dimension: int = 2,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.model = SimpleNamespace(model_name=model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[float(self.dimension)] * self.dimension for _ in texts]


def test_embedding_migration_uses_shadow_collections_and_allows_rollback(monkeypatch) -> None:
    from hippocampai.embed import embedder as embedder_module

    monkeypatch.setattr(embedder_module, "Embedder", _FakeEmbedder)
    qdrant = _FakeMigrationQdrant()
    qdrant.points["facts"]["m1"] = {"text": "alpha", "user_id": "alice"}
    qdrant.points["facts"]["m2"] = {"text": "beta", "user_id": "bob"}
    config = SimpleNamespace(
        embed_model="old-model",
        embed_dimension=2,
        collection_facts="facts",
        collection_prefs="prefs",
    )
    embedder = _FakeEmbedder()
    manager = EmbeddingMigrationManager(qdrant, embedder, config)

    migration = manager.start_migration("new-model", 4)
    assert migration.shadow_facts and migration.shadow_facts.startswith("facts__shadow_")
    assert migration.shadow_facts not in qdrant.points

    result = manager.run_migration(migration.id)
    assert result.status == MigrationStatus.READY
    assert result.total_memories == 2
    assert result.migrated_count == 2
    assert result.failed_count == 0
    assert qdrant.collections[migration.shadow_facts] == 4
    shadow = qdrant.points[migration.shadow_facts]
    assert set(shadow) == {"m1", "m2"}
    assert all(payload["embed_model"] == "new-model" for payload in shadow.values())
    # Source collection remains untouched while shadow is built.
    assert qdrant.points["facts"]["m1"]["text"] == "alpha"
    assert "embed_model" not in qdrant.points["facts"]["m1"]

    cutover = manager.cutover_migration(migration.id)
    assert cutover.status == MigrationStatus.COMPLETED
    assert qdrant.collection_facts == migration.shadow_facts
    assert config.collection_facts == migration.shadow_facts
    assert config.embed_model == "new-model"
    assert embedder.model_name == "new-model"
    assert embedder.dimension == 4

    rolled_back = manager.rollback_migration(migration.id)
    assert rolled_back.status == MigrationStatus.ROLLED_BACK
    assert qdrant.collection_facts == "facts"
    assert config.collection_facts == "facts"
    assert config.embed_model == "old-model"
    assert embedder.model_name == "old-model"
    assert embedder.dimension == 2
    # Shadow is retained after post-cutover rollback so new writes are not lost.
    assert migration.shadow_facts in qdrant.points


def test_embedding_migration_rollback_before_cutover_cleans_shadow(monkeypatch) -> None:
    from hippocampai.embed import embedder as embedder_module

    monkeypatch.setattr(embedder_module, "Embedder", _FakeEmbedder)
    qdrant = _FakeMigrationQdrant()
    qdrant.points["facts"]["m1"] = {"text": "alpha", "user_id": "alice"}
    config = SimpleNamespace(
        embed_model="old-model",
        embed_dimension=2,
        collection_facts="facts",
        collection_prefs="prefs",
    )
    manager = EmbeddingMigrationManager(qdrant, _FakeEmbedder(), config)
    migration = manager.start_migration("new-model", 3)
    assert manager.run_migration(migration.id).status == MigrationStatus.READY
    rolled_back = manager.rollback_migration(migration.id)
    assert rolled_back.status == MigrationStatus.ROLLED_BACK
    assert migration.shadow_facts in qdrant.deleted
    assert qdrant.collection_facts == "facts"
    assert config.embed_model == "old-model"


def test_scalable_retrieval_benchmark_reports_cache_and_isolation() -> None:
    from bench.scalable_retrieval import run_scalable_benchmark

    result = run_scalable_benchmark(3, 6, 2)
    assert result["documents"] == 18
    assert result["queries"] == 6
    assert result["scroll_passes"] == 6
    assert result["cached_tenant_cache_size"] == 3
    assert result["cached_query_ms"]["p50"] >= 0


def test_procedural_rules_require_trust_and_can_be_quarantined() -> None:
    manager = ProceduralMemoryManager()
    rule = ProceduralRule(
        user_id="alice", rule_text="Prefer concise answers", confidence=0.8, success_rate=0.9
    )
    manager._rules["alice"] = [rule]
    assert [r.id for r in manager.get_active_rules("alice")] == [rule.id]
    assert "Prefer concise answers" in manager.inject_rules_into_prompt("alice", "BASE")

    manager.quarantine_rule(rule.id)
    assert manager.get_active_rules("alice") == []
    assert manager.inject_rules_into_prompt("alice", "BASE") == "BASE"

    manager.release_rule(rule.id)
    assert [r.id for r in manager.get_active_rules("alice")] == [rule.id]

    low_confidence = ProceduralRule(
        user_id="alice", rule_text="Uncertain style", confidence=0.4, success_rate=0.9
    )
    low_success = ProceduralRule(
        user_id="alice", rule_text="Harmful habit", confidence=0.9, success_rate=0.2
    )
    manager._rules["alice"].extend([low_confidence, low_success])
    active_ids = {r.id for r in manager.get_active_rules("alice")}
    assert low_confidence.id not in active_ids
    assert low_success.id not in active_ids
