"""Unit tests for the isolated baseline runner safety guardrails."""

from __future__ import annotations

import pytest

from bench import run_isolated_baseline as baseline


class FakeCollection:
    def __init__(self, name: str):
        self.name = name


class FakeCollections:
    def __init__(self, names: set[str]):
        self.collections = [FakeCollection(name) for name in sorted(names)]


class FakeQdrant:
    def __init__(self, names: set[str]):
        self.names = set(names)
        self.deleted: list[str] = []

    def get_collections(self) -> FakeCollections:
        return FakeCollections(self.names)

    def delete_collection(self, collection_name: str) -> None:
        self.deleted.append(collection_name)
        self.names.discard(collection_name)


def test_remote_services_require_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://example.test:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("REDIS_URL", "redis://example.test:6379/15")
    monkeypatch.delenv("BASELINE_ALLOW_REMOTE", raising=False)

    with pytest.raises(SystemExit, match="BASELINE_ALLOW_REMOTE"):
        baseline.validate_service_config()

    monkeypatch.setenv("BASELINE_ALLOW_REMOTE", "1")
    url, key, redis = baseline.validate_service_config()
    assert url == "http://example.test:6333"
    assert key == "test-key"
    assert redis.endswith("/15")


def test_local_services_do_not_require_opt_in(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333/")
    monkeypatch.setenv("QDRANT_API_KEY", "")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/15")
    monkeypatch.delenv("BASELINE_ALLOW_REMOTE", raising=False)

    assert baseline.validate_service_config() == (
        "http://127.0.0.1:6333",
        "",
        "redis://localhost:6379/15",
    )


def test_cleanup_only_removes_new_run_collections():
    qdrant = FakeQdrant(
        {
            "preexisting_prod_facts",
            "phase2bench_run_facts",
            "hippocampai_sessions",
            "unrelated_new_collection",
        }
    )
    before = {"preexisting_prod_facts", "hippocampai_sessions"}

    removed = baseline.cleanup_created_collections(
        qdrant,
        before,
        namespace="phase2bench_run",  # noqa: F841
    )

    assert removed == ["phase2bench_run_facts"]
    assert "preexisting_prod_facts" in qdrant.names
    assert "hippocampai_sessions" in qdrant.names
    assert "unrelated_new_collection" in qdrant.names
    assert qdrant.deleted == ["phase2bench_run_facts"]


def test_category_summary_averages_metrics():
    evidence = [
        {"category": "fact", "hit_at_5": 1.0, "recall_at_5": 1.0, "mrr_at_5": 1.0},
        {"category": "fact", "hit_at_5": 0.0, "recall_at_5": 0.0, "mrr_at_5": 0.0},
        {"category": "preference", "hit_at_5": 1.0, "recall_at_5": 0.5, "mrr_at_5": 0.5},
    ]
    summary = baseline._category_summary(evidence)
    assert summary["fact"] == {
        "queries": 2,
        "hit_at_5": 0.5,
        "recall_at_5": 0.5,
        "mrr_at_5": 0.5,
    }
    assert summary["preference"]["queries"] == 1
    assert summary["preference"]["recall_at_5"] == 0.5
