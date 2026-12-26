"""Tests for Phase 16 request correlation and retrieval observability metrics."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import UUID

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from hippocampai.api.middleware import (
    BodySizeLimitMiddleware,
    RequestCorrelationMiddleware,
)
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.utils.structured_logging import get_request_id

pytestmark = pytest.mark.unit


def _correlation_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=8)
    app.add_middleware(RequestCorrelationMiddleware)

    @app.get("/echo")
    async def echo(request: Request) -> dict[str, str]:
        return {
            "state": getattr(request.state, "request_id", ""),
            "context": get_request_id(),
        }

    @app.post("/echo")
    async def echo_post(request: Request) -> dict[str, str]:
        return {
            "state": getattr(request.state, "request_id", ""),
            "context": get_request_id(),
        }

    return app


class TestRequestCorrelationMiddleware:
    def test_accepts_and_propagates_valid_request_id(self):
        client = TestClient(_correlation_app())
        response = client.get("/echo", headers={"X-Request-ID": "client-req-1"})
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == "client-req-1"
        assert response.json() == {"state": "client-req-1", "context": "client-req-1"}

    def test_generates_uuid_when_missing_or_invalid_and_on_errors(self):
        client = TestClient(_correlation_app())
        first = client.get("/echo")
        assert first.status_code == 200
        generated = first.headers["X-Request-ID"]
        UUID(generated)
        assert first.json() == {"state": generated, "context": generated}

        second = client.get("/echo")
        assert second.headers["X-Request-ID"] != generated

        invalid = client.get("/echo", headers={"X-Request-ID": "not valid id"})
        assert invalid.status_code == 200
        replacement = invalid.headers["X-Request-ID"]
        UUID(replacement)
        assert replacement != "not valid id"

        too_long = client.get("/echo", headers={"X-Request-ID": "x" * 200})
        UUID(too_long.headers["X-Request-ID"])

        oversized = client.post(
            "/echo",
            content=b"x" * 20,
            headers={"X-Request-ID": "body-req"},
        )
        assert oversized.status_code == 413
        assert oversized.headers["X-Request-ID"] == "body-req"

    def test_async_app_registers_correlation_middleware(self):
        from hippocampai.api import async_app

        middleware_classes = [entry.cls for entry in async_app.app.user_middleware]
        assert RequestCorrelationMiddleware in middleware_classes


class FakeHistogram:
    def __init__(self):
        self.calls: list[tuple[str, float]] = []

    def labels(self, **labels):
        stage = labels.get("stage", "?")

        class _Child:
            def __init__(self, parent):
                self.parent = parent

            def observe(self, value):
                self.parent.calls.append((stage, value))

        return _Child(self)


class FakeQdrant:
    collection_facts = "phase16_facts"
    collection_prefs = "phase16_prefs"

    def __init__(self):
        now = datetime.now(timezone.utc).isoformat()
        self.payload = {
            "id": "m1",
            "user_id": "alice",
            "text": "Alice likes tea",
            "type": "fact",
            "importance": 5.0,
            "confidence": 0.9,
            "tags": [],
            "created_at": now,
            "updated_at": now,
            "metadata": {},
            "is_deleted": False,
            "is_archived": False,
        }

    def search(self, collection_name, vector, limit, filters=None):
        return [{"id": "m1", "score": 0.9, "payload": self.payload}]

    def get_many(self, collection_name, ids):
        return []

    def scroll(self, collection_name, limit=10000, filters=None):
        return []


class FakeEmbedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class FakeReranker:
    def rerank(self, query, candidates, top_k):
        return [(doc_id, text, score, 1.0) for doc_id, text, score in candidates][:top_k]


class TestRetrievalStageMetrics:
    def test_retriever_records_stage_durations(self, monkeypatch):
        fake_metric = FakeHistogram()
        monkeypatch.setattr(
            "hippocampai.retrieval.retriever.retrieval_stage_duration_seconds",
            fake_metric,
        )
        retriever = HybridRetriever(
            qdrant_store=FakeQdrant(),
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            top_k_qdrant=5,
            top_k_final=5,
        )
        results = retriever.retrieve("tea", user_id="alice", k=3, search_mode=SearchMode.HYBRID)
        assert results
        stages = {stage for stage, _ in fake_metric.calls}
        assert {
            "embedding",
            "vector_search",
            "bm25_search",
            "hydrate",
            "fusion",
            "rerank",
            "scoring",
        }.issubset(stages)
        assert all(duration >= 0 for _, duration in fake_metric.calls)
        assert fake_metric.calls

    def test_vector_only_skips_bm25_stage(self, monkeypatch):
        fake_metric = FakeHistogram()
        monkeypatch.setattr(
            "hippocampai.retrieval.retriever.retrieval_stage_duration_seconds",
            fake_metric,
        )
        retriever = HybridRetriever(
            qdrant_store=FakeQdrant(),
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            top_k_qdrant=5,
            top_k_final=5,
        )
        retriever.retrieve("tea", user_id="alice", k=3, search_mode=SearchMode.VECTOR_ONLY)
        stages = {stage for stage, _ in fake_metric.calls}
        assert "vector_search" in stages
        assert "bm25_search" not in stages

    def test_metric_failure_is_swallowed(self, monkeypatch):
        bad_metric = MagicMock()
        bad_metric.labels.side_effect = RuntimeError("metrics unavailable")
        monkeypatch.setattr(
            "hippocampai.retrieval.retriever.retrieval_stage_duration_seconds",
            bad_metric,
        )
        retriever = HybridRetriever(
            qdrant_store=FakeQdrant(),
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            top_k_qdrant=5,
            top_k_final=5,
        )
        results = retriever.retrieve("tea", user_id="alice", k=3)
        assert results


class FakeMetric:
    def __init__(self):
        self.labels_calls: list[dict] = []
        self.observations: list[tuple[dict, float]] = []
        self.increments: list[dict] = []

    def inc(self, amount=1):
        self.increments.append(None)

    def observe(self, value):
        self.observations.append((None, value))

    def labels(self, **labels):
        self.labels_calls.append(labels)

        class _Child:
            def __init__(self, parent):
                self.parent = parent

            def inc(self, amount=1):
                self.parent.increments.append(labels)

            def observe(self, value):
                self.parent.observations.append((labels, value))

        return _Child(self)


class FakeMetricsRetriever:
    top_k_qdrant = 10

    def __init__(self):
        self.retrieve_calls = 0

    def needs_bm25_rebuild(self, user_id, last_write_ts=0.0):
        return False

    def retrieve(self, **kwargs):
        self.retrieve_calls += 1
        return []


class TestServiceRecallMetrics:
    @pytest.mark.asyncio
    async def test_cache_miss_hit_and_hybrid_metrics(self, monkeypatch):
        import hippocampai.monitoring.prometheus_metrics as metrics_module
        from hippocampai.services.memory_service import MemoryManagementService

        metrics = {
            name: FakeMetric()
            for name in (
                "cache_hits_total",
                "cache_misses_total",
                "search_requests_total",
                "search_results_count",
                "search_duration_seconds",
            )
        }
        for name, metric in metrics.items():
            monkeypatch.setattr(metrics_module, name, metric)

        store = LocalMemoryKVStore(cache_ttl=60)
        await store.connect()
        try:
            service = MemoryManagementService.__new__(MemoryManagementService)
            service.redis = store
            service.retriever = FakeMetricsRetriever()
            service.query_cache_ttl = 60
            assert await service.recall_memories("tea", user_id="alice") == []
            assert await service.recall_memories("tea", user_id="alice") == []
            assert service.retriever.retrieve_calls == 1
            assert {"cache_type": "query"} in metrics["cache_misses_total"].increments
            assert {"cache_type": "query"} in metrics["cache_hits_total"].increments
            assert {"search_type": "hybrid", "status": "success"} in (
                metrics["search_requests_total"].increments
            )
            assert {"search_type": "cache", "status": "success"} in (
                metrics["search_requests_total"].increments
            )
            assert metrics["search_duration_seconds"].observations
            assert len(metrics["search_results_count"].observations) == 1
        finally:
            await store.close()
