"""Phase 76 profile: bounded candidate pruning on hybrid retrieval.

Uses deterministic in-process stub backends so the profile isolates candidate
post-processing and pruning overhead without network/model variance. Run before/
after optimizer changes to compare candidate work and tail latency honestly.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, n_docs: int = 80) -> None:
        self.points: dict[str, list[dict[str, Any]]] = {}
        for collection in (self.collection_facts, self.collection_prefs):
            rows = []
            for index in range(n_docs):
                doc_id = f"{collection[:1]}{index}"
                payload = {
                    "id": doc_id,
                    "user_id": "alice",
                    "text": (
                        f"Alice memory {doc_id} about harbor telescope project notes "
                        f"and evidence number {index}"
                    ),
                    "type": "fact",
                    "session_id": f"s{index % 12}",
                    "importance": 5.0,
                    "confidence": 0.9,
                    "tags": [],
                    "created_at": "2025-05-01T00:00:00+00:00",
                    "updated_at": "2025-05-01T00:00:00+00:00",
                    "metadata": {},
                    "is_deleted": False,
                    "is_archived": False,
                }
                rows.append({"id": doc_id, "payload": payload})
            self.points[collection] = rows
        self.search_calls = 0
        self.get_many_calls = 0

    def is_collection_empty(self, collection: str) -> bool:
        return False

    def search(
        self,
        collection_name: str,
        vector: Any,
        limit: int = 100,
        filters: dict | None = None,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        self.search_calls += 1
        rows = self.points[collection_name]
        return [
            {
                "id": row["id"],
                "score": 1.0 - index / (len(rows) + 10),
                "payload": row["payload"],
            }
            for index, row in enumerate(rows[: max(1, int(limit))])
        ]

    def get_many(self, collection_name: str, ids: list[str]) -> list[dict[str, Any]]:
        self.get_many_calls += 1
        wanted = set(ids)
        return [
            {"id": row["id"], "payload": row["payload"]}
            for row in self.points[collection_name]
            if row["id"] in wanted
        ]


class _Embedder:
    def encode_single(self, text: str) -> np.ndarray:
        return np.array([0.1, 0.2], dtype=np.float32)


class _Reranker:
    def __init__(self) -> None:
        self.calls = 0
        self.pairs = 0

    def rerank(self, query: str, candidates: list[tuple[str, str, float]], top_k: int = 20):
        self.calls += 1
        self.pairs += len(candidates)
        scored = [
            (doc_id, text, score, float(1.0 - rank / max(1, len(candidates) + 1)))
            for rank, (doc_id, text, score) in enumerate(candidates)
        ]
        return scored[:top_k]


def _run_case(prune_limit: int, queries: int, n_docs: int) -> dict[str, Any]:
    qdrant = _Qdrant(n_docs=n_docs)
    reranker = _Reranker()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=reranker,
        top_k_qdrant=n_docs,
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        candidate_prune_limit=prune_limit,
        adaptive_rerank_escalation=False,
        search_workers=1,
        lexical_db_path=None,
    )
    latencies: list[float] = []
    dropped: list[int] = []
    top_ids: list[list[str]] = []
    for index in range(queries):
        started = time.perf_counter()
        results = retriever.retrieve(
            f"What did Alice record about the harbor telescope project {index}?",
            "alice",
            k=5,
            search_mode=SearchMode.HYBRID,
            enable_reranking=True,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        dropped.append(int(results[0].breakdown.get("candidate_prune_dropped", 0)) if results else 0)
        top_ids.append([result.memory.id for result in results])
    retriever.close_lexical_store()
    return {
        "prune_limit": prune_limit,
        "queries": queries,
        "n_docs_per_collection": n_docs,
        "p50_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)], 3),
        "mean_ms": round(statistics.mean(latencies), 3),
        "qdrant_search_calls": qdrant.search_calls // queries,
        "qdrant_get_many_calls": qdrant.get_many_calls // queries,
        "rerank_calls": reranker.calls // queries,
        "rerank_pairs": reranker.pairs // queries,
        "candidate_prune_dropped_mean": round(statistics.mean(dropped), 2),
        "top_ids_sample": top_ids[0] if top_ids else [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--n-docs", type=int, default=80)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "docs"
        / "benchmarks"
        / "phase62-70-certification"
        / "retrieval"
        / "phase76_profile.json",
    )
    args = parser.parse_args(argv)
    cases = [
        _run_case(limit, args.queries, args.n_docs)
        for limit in (0, 40, 80, 120)
    ]
    baseline = cases[0]
    for case in cases[1:]:
        case["top_k_identical_to_unpruned"] = (
            case["top_ids_sample"] == baseline["top_ids_sample"]
        )
    artifact = {
        "schema_version": 1,
        "phase": 76,
        "workload": (
            "deterministic in-process hybrid retrieval stub (2 collections x n_docs, "
            "rerank enabled, balanced profile, k=5); isolates candidate pruning overhead"
        ),
        "cases": cases,
        "notes": [
            "Stub backends isolate pruning/scoring overhead; they are not an end-to-end Qdrant/model certification.",
            "Shipped default RETRIEVAL_CANDIDATE_PRUNE_LIMIT=0 (disabled) preserves published full-dataset certification until a full-dataset ablation proves net gain; opt-in values can be evaluated via RETRIEVAL_CANDIDATE_PRUNE_LIMIT.",
            "Retrieval quality remains governed by full-dataset evaluation artifacts.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    for case in cases:
        print(
            f"prune={case['prune_limit']:>3} p50={case['p50_ms']:.3f}ms "
            f"p95={case['p95_ms']:.3f}ms dropped={case['candidate_prune_dropped_mean']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
