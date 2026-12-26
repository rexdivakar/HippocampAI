"""Scalable synthetic benchmark for tenant-isolated keyword retrieval.

Run with e.g. ``python -m bench.scalable_retrieval --tenants 8 --memories 500``.
This complements ``bench/ci_benchmarks.py`` by measuring tenant switching with
the bounded per-tenant BM25 cache on representative corpus sizes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any, Optional

import numpy as np

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever


class _SyntheticQdrant:
    collection_facts = "bench_facts"
    collection_prefs = "bench_prefs"

    def __init__(self) -> None:
        self.points: list[dict[str, Any]] = []
        self.scrolls = 0

    def add_tenant(self, user_id: str, count: int) -> None:
        for i in range(count):
            text = f"tenant {user_id} memory {i} keyword{i % 17} unique{user_id}"
            self.points.append(
                {
                    "id": f"{user_id}-{i}",
                    "collection": self.collection_facts,
                    "payload": {
                        "id": f"{user_id}-{i}",
                        "user_id": user_id,
                        "text": text,
                        "type": "fact",
                        "session_id": f"{user_id}-session-{i % 5}",
                        "importance": 5.0,
                        "confidence": 0.9,
                        "tags": [],
                        "created_at": "2026-01-01T00:00:00+00:00",
                        "updated_at": "2026-01-01T00:00:00+00:00",
                        "metadata": {},
                        "is_deleted": False,
                        "is_archived": False,
                    },
                }
            )

    def scroll_all(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        page_size: int = 1000,
    ) -> list[dict[str, Any]]:
        self.scrolls += 1
        user_id = (filters or {}).get("user_id")
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["payload"]["user_id"] == user_id
        ]

    def get_many(self, collection_name: str, ids: list[str]) -> list[dict[str, Any]]:
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["id"] in wanted
        ]


class _NoopEmbedder:
    def encode_single(self, text: str) -> np.ndarray:
        return np.array([0.0], dtype=np.float32)


class _NoopReranker:
    def rerank(self, query: str, candidates: list[Any], top_k: int = 20) -> list[Any]:
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


def run_scalable_benchmark(
    tenants: int, memories_per_tenant: int, queries_per_tenant: int = 5
) -> dict[str, Any]:
    """Measure tenant build, revisit and lexical query latency with isolation checks."""
    if tenants <= 0 or memories_per_tenant <= 0 or queries_per_tenant <= 0:
        raise ValueError("tenants, memories_per_tenant, queries_per_tenant must be > 0")

    qdrant = _SyntheticQdrant()
    for tenant in range(tenants):
        qdrant.add_tenant(f"tenant-{tenant}", memories_per_tenant)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_NoopEmbedder(),
        reranker=_NoopReranker(),
        top_k_qdrant=100,
        top_k_final=20,
        bm25_max_tenants=max(1, tenants),
    )

    first_build_ms: list[float] = []
    tenant_switch_ms: list[float] = []
    for tenant in range(tenants):
        user_id = f"tenant-{tenant}"
        before = qdrant.scrolls
        started = time.perf_counter()
        hits = retriever.retrieve(
            f"keyword{tenant % 17} unique{user_id}",
            user_id,
            k=5,
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        first_build_ms.append((time.perf_counter() - started) * 1000)
        if qdrant.scrolls - before != 2:
            raise RuntimeError("First tenant query did not build exactly two collections")
        if not hits or any(hit.memory.user_id != user_id for hit in hits):
            raise RuntimeError("Tenant isolation check failed during first build")

    scrolls_after_build = qdrant.scrolls
    query_count = 0
    for _ in range(queries_per_tenant):
        for tenant in range(tenants):
            user_id = f"tenant-{tenant}"
            started = time.perf_counter()
            hits = retriever.retrieve(
                f"keyword{tenant % 17} unique{user_id}",
                user_id,
                k=5,
                search_mode=SearchMode.KEYWORD_ONLY,
                enable_reranking=False,
            )
            tenant_switch_ms.append((time.perf_counter() - started) * 1000)
            query_count += 1
            if not hits or any(hit.memory.user_id != user_id for hit in hits):
                raise RuntimeError("Tenant isolation check failed during cached queries")

    if qdrant.scrolls != scrolls_after_build:
        raise RuntimeError("Cached tenant revisit unexpectedly rescanned Qdrant")

    def p95(values: list[float]) -> float:
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(0.95 * len(ordered)))
        return ordered[index]

    return {
        "tenants": tenants,
        "memories_per_tenant": memories_per_tenant,
        "documents": tenants * memories_per_tenant,
        "queries": query_count,
        "scroll_passes": qdrant.scrolls,
        "cached_tenant_cache_size": len(retriever._bm25_cache),
        "first_build_ms": {
            "mean": statistics.mean(first_build_ms),
            "p95": p95(first_build_ms),
        },
        "cached_query_ms": {
            "mean": statistics.mean(tenant_switch_ms),
            "p50": statistics.median(tenant_switch_ms),
            "p95": p95(tenant_switch_ms),
        },
        "queries_per_second": query_count / max(0.001, sum(tenant_switch_ms) / 1000),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenants", type=int, default=8)
    parser.add_argument("--memories", type=int, default=500)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    result = run_scalable_benchmark(args.tenants, args.memories, args.queries)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
