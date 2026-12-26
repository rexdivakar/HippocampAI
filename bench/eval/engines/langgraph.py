"""LangGraph engine adapter for the workbench harness.

Wraps LangGraph's in-memory ``InMemoryStore`` with semantic search so the same
harness and datasets can score it. This is a volatile, process-local baseline
(not LangGraph's production Postgres store) and is intended for matched
retrieval-evidence comparisons on identical encoders.

Install: ``pip install langgraph-checkpoint sentence-transformers``. Set
``BENCH_MODEL_PATH`` (or ``EMBED_MODEL``) to a local embedding model directory;
otherwise ``BAAI/bge-small-en-v1.5`` is used.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class _Mem:
    id: str
    text: str


@dataclass
class _Result:
    memory: _Mem
    score: float


class LangGraphAdapter:
    """Map a LangGraph store's put/search API to the harness contract."""

    def __init__(self, store: Any) -> None:
        self.store = store

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> _Mem:
        key = uuid.uuid4().hex
        self.store.put((user_id,), key, {"text": text})
        return _Mem(id=key, text=text)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[_Result]:
        items = self.store.search((user_id,), query=query, limit=k)
        results: list[_Result] = []
        for item in items:
            value = getattr(item, "value", None)
            if isinstance(value, dict):
                text = str(value.get("text") or value.get("content") or "")
            else:
                text = str(value or "")
            mem_id = str(getattr(item, "key", None) or uuid.uuid4())
            score = getattr(item, "score", 0.0)
            results.append(
                _Result(
                    memory=_Mem(id=mem_id, text=text),
                    score=float(score) if isinstance(score, (int, float)) else 0.0,
                )
            )
        return results


def build(embedder: Callable[[list[str]], list[list[float]]] | None = None) -> LangGraphAdapter:
    """Construct an isolated in-memory LangGraph store for harness scoring."""
    try:
        from langgraph.store.memory import InMemoryStore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "The LangGraph engine adapter requires 'langgraph-checkpoint'. "
            "Install it with: pip install langgraph-checkpoint sentence-transformers"
        ) from exc

    if embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "The LangGraph engine adapter embeds through sentence-transformers. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        model_path = (
            os.getenv("BENCH_MODEL_PATH") or os.getenv("EMBED_MODEL") or "BAAI/bge-small-en-v1.5"
        )
        model = SentenceTransformer(model_path, device="cpu")

        def embedder(texts: list[str]) -> list[list[float]]:
            return model.encode(texts, normalize_embeddings=True).tolist()

    dims = len(embedder(["dimension probe"])[0])
    store = InMemoryStore(index={"dims": dims, "embed": embedder, "fields": ["text"]})
    return LangGraphAdapter(store)
