#!/usr/bin/env python3
"""Local Phase 16 verification: request correlation and retrieval stage metrics."""

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


class FakeHistogram:
    def __init__(self):
        self.calls = []

    def labels(self, **labels):
        stage = labels["stage"]
        parent = self

        class _Child:
            def observe(self, value):
                parent.calls.append((stage, value))

        return _Child()


class FakeQdrant:
    collection_facts = "phase16_local_facts"
    collection_prefs = "phase16_local_prefs"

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


def middleware_checks() -> None:
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from hippocampai.api.middleware import (
        BodySizeLimitMiddleware,
        RequestCorrelationMiddleware,
    )
    from hippocampai.utils.structured_logging import get_request_id

    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=8)
    app.add_middleware(RequestCorrelationMiddleware)

    @app.get("/echo")
    async def echo(request: Request):
        return {
            "state": getattr(request.state, "request_id", ""),
            "context": get_request_id(),
        }

    @app.post("/echo")
    async def echo_post(request: Request):
        return {"state": getattr(request.state, "request_id", "")}

    client = TestClient(app)
    response = client.get("/echo", headers={"X-Request-ID": "client-req-1"})
    check(
        response.status_code == 200
        and response.headers["X-Request-ID"] == "client-req-1"
        and response.json() == {"state": "client-req-1", "context": "client-req-1"},
        "valid incoming X-Request-ID is preserved in response, state and log context",
    )
    generated = client.get("/echo")
    request_id = generated.headers["X-Request-ID"]
    UUID(request_id)
    check(
        generated.json()["state"] == request_id and generated.json()["context"] == request_id,
        "missing X-Request-ID generates UUID bound to request and log context",
    )
    invalid = client.get("/echo", headers={"X-Request-ID": "not valid id"})
    replacement = invalid.headers["X-Request-ID"]
    UUID(replacement)
    check(
        replacement != "not valid id",
        "invalid incoming X-Request-ID is replaced with a safe UUID",
    )
    oversized = client.post("/echo", content=b"x" * 20, headers={"X-Request-ID": "body-req"})
    check(
        oversized.status_code == 413 and oversized.headers["X-Request-ID"] == "body-req",
        "correlation ID is attached to middleware-generated 413 responses",
    )


async def async_checks() -> None:
    import hippocampai.monitoring.prometheus_metrics as metrics_module
    import hippocampai.retrieval.retriever as retriever_module
    from hippocampai.models.search import SearchMode
    from hippocampai.retrieval.retriever import HybridRetriever
    from hippocampai.services.memory_service import MemoryManagementService
    from hippocampai.storage.local_store import LocalMemoryKVStore

    fake_metric = FakeHistogram()
    original_metric = retriever_module.retrieval_stage_duration_seconds
    retriever_module.retrieval_stage_duration_seconds = fake_metric
    try:
        retriever = HybridRetriever(
            qdrant_store=FakeQdrant(),
            embedder=FakeEmbedder(),
            reranker=FakeReranker(),
            top_k_qdrant=5,
            top_k_final=5,
        )
        results = retriever.retrieve("tea", user_id="alice", k=3, search_mode=SearchMode.HYBRID)
    finally:
        retriever_module.retrieval_stage_duration_seconds = original_metric
    stages = {stage for stage, _ in fake_metric.calls}
    check(
        bool(results)
        and {
            "embedding",
            "vector_search",
            "bm25_search",
            "hydrate",
            "fusion",
            "rerank",
            "scoring",
        }.issubset(stages)
        and all(value >= 0 for _, value in fake_metric.calls),
        "hybrid retrieval records duration for every pipeline stage",
    )

    class FakeMetric:
        def __init__(self):
            self.increments = []
            self.observations = []

        def labels(self, **labels):
            parent = self

            class _Child:
                def inc(self, amount=1):
                    parent.increments.append(labels)

                def observe(self, value):
                    parent.observations.append((labels, value))

            return _Child()

        def observe(self, value):
            self.observations.append((None, value))

    class FakeMetricsRetriever:
        top_k_qdrant = 10

        def __init__(self):
            self.retrieve_calls = 0

        def needs_bm25_rebuild(self, user_id, last_write_ts=0.0):
            return False

        def retrieve(self, **kwargs):
            self.retrieve_calls += 1
            return []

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
    originals = {name: getattr(metrics_module, name) for name in metrics}
    for name, metric in metrics.items():
        setattr(metrics_module, name, metric)
    store = LocalMemoryKVStore(cache_ttl=60)
    await store.connect()
    try:
        service = MemoryManagementService.__new__(MemoryManagementService)
        service.redis = store
        service.retriever = FakeMetricsRetriever()
        service.query_cache_ttl = 60
        assert await service.recall_memories("tea", user_id="alice") == []
        assert await service.recall_memories("tea", user_id="alice") == []
    finally:
        for name, metric in originals.items():
            setattr(metrics_module, name, metric)
        await store.close()
    check(
        service.retriever.retrieve_calls == 1
        and {"cache_type": "query"} in metrics["cache_misses_total"].increments
        and {"cache_type": "query"} in metrics["cache_hits_total"].increments
        and {"search_type": "hybrid", "status": "success"}
        in metrics["search_requests_total"].increments
        and {"search_type": "cache", "status": "success"}
        in metrics["search_requests_total"].increments,
        "service recall metrics distinguish cache misses/hits and hybrid/cache searches",
    )


def main() -> int:
    middleware_checks()
    asyncio.run(async_checks())
    print("Phase 16 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
