"""Controlled local retrieval baselines for fairness Track A.

These adapters all receive the **same raw records** (one memory record per
ingested turn, no extraction/consolidation/graph) and run on the same machine,
so they isolate retrieval strategy rather than engine-native memory features:

- ``dense_qdrant``: Qdrant in-memory dense-vector nearest-neighbor search with
  the configured embedding model (cosine metric, per-user payload filter).
- ``bm25_sparse``: pure Okapi BM25 sparse lexical retrieval (no embeddings).
- ``dense_sparse_hybrid``: same dense vectors + BM25 fused with normalized
  weighted scores (default 0.5 / 0.5), deterministic tie-break by insertion.
- ``raw_history``: recency-ordered raw conversation history baseline
  (query-independent; upper bound on context stuffing, not a retriever).
- ``no_memory``: returns no records (lower-bound control).

They complement engine adapters (HippocampAI, Mem0, LangGraph, Zep), which are
reported under their native-engine track and must not be merged into one
leaderboard with these controlled baselines.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class _Mem:
    id: str
    text: str
    session_id: Optional[str] = None


@dataclass
class _Result:
    memory: _Mem
    score: float


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by sparse/hybrid baselines."""
    return _TOKEN_RE.findall((text or "").lower())


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class _DefaultEmbedder:
    """Local sentence-transformers embedder using the same env overrides as other adapters."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        from hippocampai.embed.embedder import Embedder

        self.model_name = (
            model_name
            or os.getenv("BENCH_MODEL_PATH")
            or os.getenv("EMBED_MODEL")
            or os.getenv("EMBED_MODEL_NAME")
            or "BAAI/bge-small-en-v1.5"
        )
        self._embedder = Embedder(
            model_name=self.model_name,
            quantized=os.getenv("BENCH_EMBED_QUANTIZED", "").lower() in {"1", "true", "yes"},
        )

    def encode(self, texts: list[str]) -> Any:
        return self._embedder.encode(texts)


def _embed_and_normalize(embedder: Any, texts: list[str]) -> list[list[float]]:
    if hasattr(embedder, "encode"):
        raw = embedder.encode(texts)
    else:
        raw = embedder(texts)
    import numpy as np

    values = np.asarray(raw, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (values / norms).astype(float).tolist()


class _OkapiBM25:
    """Small deterministic Okapi BM25 implementation for per-user corpora."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)

    def score(
        self, documents: list[list[str]], query_tokens: list[str]
    ) -> list[float]:
        if not documents or not query_tokens:
            return [0.0 for _ in documents]
        n_docs = len(documents)
        avgdl = sum(len(doc) for doc in documents) / n_docs if n_docs else 0.0
        if avgdl <= 0:
            return [0.0 for _ in documents]
        df: Counter[str] = Counter()
        for doc in documents:
            for term in set(doc):
                df[term] += 1
        query_terms = [term for term in dict.fromkeys(query_tokens)]
        scores: list[float] = []
        for doc in documents:
            tf = Counter(doc)
            doc_len = len(doc)
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denominator = freq + self.k1 * (1.0 - self.b + self.b * doc_len / avgdl)
                score += idf * (freq * (self.k1 + 1.0)) / denominator
            scores.append(score)
        return scores


class BM25SparseAdapter:
    """Sparse-only Okapi BM25 baseline over raw ingested records."""

    engine_name = "bm25_sparse"
    package_name = "builtin-baseline"
    engine_metadata = {
        "paradigm": "sparse_lexical_bm25",
        "controlled_records": True,
        "extraction": "none",
        "fusion": None,
        "track": "A_controlled_retrieval",
    }

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.bm25 = _OkapiBM25(k1=self.k1, b=self.b)
        self.package_version = "1.0"
        self.engine_metadata = {
            **type(self).engine_metadata,
            "bm25_k1": self.k1,
            "bm25_b": self.b,
        }
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._counter = 0

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        self._counter += 1
        memory_id = f"bm25-{self._counter}"
        self._rows.setdefault(user_id, []).append(
            {
                "id": memory_id,
                "text": text,
                "session_id": session_id,
                "tokens": tokenize(text),
                "order": self._counter,
            }
        )
        return _Mem(id=memory_id, text=text, session_id=session_id)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        rows = self._rows.get(user_id, [])
        if not rows or k <= 0:
            return []
        scores = self.bm25.score([row["tokens"] for row in rows], tokenize(query))
        ranked = sorted(
            zip(rows, scores), key=lambda pair: (-pair[1], pair[0]["order"])
        )
        return [
            _Result(
                memory=_Mem(
                    id=row["id"], text=row["text"], session_id=row["session_id"]
                ),
                score=float(score),
            )
            for row, score in ranked
            if score > 0
        ][:k]


class QdrantDenseAdapter:
    """Dense-only Qdrant retrieval baseline using the configured embedding model."""

    engine_name = "dense_qdrant"
    package_name = "qdrant-client"

    def __init__(
        self,
        embedder: Any = None,
        *,
        client: Any = None,
        collection_name: str = "bench_dense_baseline",
        distance: str = "cosine",
    ) -> None:
        self.embedder = embedder or _DefaultEmbedder()
        self.model_name = getattr(self.embedder, "model_name", None)
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(":memory:")
        self.client = client
        self.collection_name = collection_name
        self.distance = distance
        self.package_version = _package_version("qdrant-client")
        self.engine_metadata = {
            "paradigm": "dense_vector_only",
            "controlled_records": True,
            "extraction": "none",
            "backing_store": "qdrant_in_memory",
            "distance": distance,
            "embedding_model": self.model_name,
            "fusion": None,
            "track": "A_controlled_retrieval",
        }
        self._counter = 0
        self._collection_ready = False

    def _point_id(self, memory_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.engine_name}:{memory_id}"))

    def _ensure_collection(self, dimension: int) -> None:
        if self._collection_ready:
            return
        from qdrant_client.models import Distance, VectorParams

        distance = Distance.COSINE if self.distance == "cosine" else Distance.EUCLID
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dimension, distance=distance),
        )
        self._collection_ready = True

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        from qdrant_client.models import PointStruct

        vector = _embed_and_normalize(self.embedder, [text])[0]
        self._ensure_collection(len(vector))
        self._counter += 1
        memory_id = f"dense-{self._counter}"
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=self._point_id(memory_id),
                    vector=vector,
                    payload={
                        "id": memory_id,
                        "text": text,
                        "user_id": user_id,
                        "session_id": session_id,
                    },
                )
            ],
        )
        return _Mem(id=memory_id, text=text, session_id=session_id)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        if k <= 0 or not self._collection_ready:
            return []
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_vector = _embed_and_normalize(self.embedder, [query])[0]
        query_filter = Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        )
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=k,
                with_payload=True,
            )
            points = list(getattr(response, "points", []) or [])
        else:  # pragma: no cover - older qdrant-client compatibility
            points = list(
                self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=k,
                    with_payload=True,
                )
            )
        results: list[_Result] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            memory_id = str(payload.get("id") or point.id)
            results.append(
                _Result(
                    memory=_Mem(
                        id=memory_id,
                        text=str(payload.get("text") or ""),
                        session_id=payload.get("session_id"),
                    ),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                )
            )
        return results


class DenseSparseHybridAdapter:
    """Dense + BM25 hybrid baseline with normalized weighted score fusion."""

    engine_name = "dense_sparse_hybrid"
    package_name = "builtin-baseline"

    def __init__(
        self,
        embedder: Any = None,
        *,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if dense_weight < 0 or sparse_weight < 0 or dense_weight + sparse_weight <= 0:
            raise ValueError("dense_weight/sparse_weight must be non-negative and sum > 0")
        self.embedder = embedder or _DefaultEmbedder()
        self.model_name = getattr(self.embedder, "model_name", None)
        self.dense_weight = float(dense_weight)
        self.sparse_weight = float(sparse_weight)
        self.package_version = "1.0"
        self.bm25 = _OkapiBM25(k1=k1, b=b)
        self.engine_metadata = {
            "paradigm": "dense_sparse_hybrid",
            "controlled_records": True,
            "extraction": "none",
            "embedding_model": self.model_name,
            "fusion": "minmax_normalized_weighted_score",
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "bm25_k1": float(k1),
            "bm25_b": float(b),
            "track": "A_controlled_retrieval",
        }
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._counter = 0

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        vector = _embed_and_normalize(self.embedder, [text])[0]
        self._counter += 1
        memory_id = f"hybrid-{self._counter}"
        self._rows.setdefault(user_id, []).append(
            {
                "id": memory_id,
                "text": text,
                "session_id": session_id,
                "tokens": tokenize(text),
                "vector": vector,
                "order": self._counter,
            }
        )
        return _Mem(id=memory_id, text=text, session_id=session_id)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        rows = self._rows.get(user_id, [])
        if not rows or k <= 0:
            return []
        query_vector = _embed_and_normalize(self.embedder, [query])[0]
        dense_scores = [
            sum(a * b for a, b in zip(row["vector"], query_vector, strict=False))
            for row in rows
        ]
        sparse_scores = self.bm25.score([row["tokens"] for row in rows], tokenize(query))
        dense_low, dense_high = min(dense_scores), max(dense_scores)
        dense_span = dense_high - dense_low
        normalized_dense = [
            ((score - dense_low) / dense_span) if dense_span > 0 else 1.0
            for score in dense_scores
        ]
        sparse_high = max(sparse_scores) if sparse_scores else 0.0
        normalized_sparse = [
            (score / sparse_high) if sparse_high > 0 else 0.0 for score in sparse_scores
        ]
        combined = [
            self.dense_weight * dense
            + self.sparse_weight * sparse
            for dense, sparse in zip(normalized_dense, normalized_sparse, strict=False)
        ]
        if self.dense_weight == 0:
            ranked_with_sparse = sorted(
                zip(rows, combined, sparse_scores, strict=False),
                key=lambda item: (-item[1], item[0]["order"]),
            )
            ranked = [
                (row, score)
                for row, score, sparse_score in ranked_with_sparse
                if sparse_score > 0
            ]
        else:
            ranked_with_dense = sorted(
                zip(rows, combined, strict=False),
                key=lambda item: (-item[1], item[0]["order"]),
            )
            ranked = list(ranked_with_dense)
        return [
            _Result(
                memory=_Mem(
                    id=row["id"], text=row["text"], session_id=row["session_id"]
                ),
                score=float(score),
            )
            for row, score in ranked
        ][:k]


class RawHistoryAdapter:
    """Query-independent recency baseline returning the most recent raw turns."""

    engine_name = "raw_history"
    package_name = "builtin-baseline"
    package_version = "1.0"
    engine_metadata = {
        "paradigm": "raw_recency_history",
        "controlled_records": True,
        "extraction": "none",
        "retrieval": "last_k_records_no_query",
        "fusion": None,
        "track": "A_controlled_retrieval",
    }

    def __init__(self) -> None:
        self._rows: dict[str, list[_Mem]] = {}
        self._counter = 0

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        self._counter += 1
        memory = _Mem(id=f"raw-{self._counter}", text=text, session_id=session_id)
        self._rows.setdefault(user_id, []).append(memory)
        return memory

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        if k <= 0:
            return []
        rows = self._rows.get(user_id, [])
        return [
            _Result(memory=memory, score=0.0)
            for memory in reversed(rows[-k:])
        ]


class NoMemoryAdapter:
    """Lower-bound control that stores nothing retrievable."""

    engine_name = "no_memory"
    package_name = "builtin-baseline"
    package_version = "1.0"
    engine_metadata = {
        "paradigm": "no_memory_lower_bound",
        "controlled_records": True,
        "extraction": "none",
        "retrieval": "none",
        "fusion": None,
        "track": "A_controlled_retrieval",
    }

    def __init__(self) -> None:
        self._counter = 0

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        self._counter += 1
        return _Mem(id=f"none-{self._counter}", text=text, session_id=session_id)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        return []


def build_dense_qdrant() -> QdrantDenseAdapter:
    return QdrantDenseAdapter()


def build_bm25() -> BM25SparseAdapter:
    return BM25SparseAdapter()


def build_hybrid() -> DenseSparseHybridAdapter:
    return DenseSparseHybridAdapter()


def build_raw_history() -> RawHistoryAdapter:
    return RawHistoryAdapter()


def build_no_memory() -> NoMemoryAdapter:
    return NoMemoryAdapter()
