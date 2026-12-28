"""LangGraph engine adapter for the workbench harness.

Wraps LangGraph's in-memory ``InMemoryStore`` with semantic search so the same
harness and datasets can score it. This is a volatile, process-local baseline
(not LangGraph's production Postgres store) and is intended for matched
retrieval-evidence comparisons on identical encoders.

Version pin (from the isolated memory-comparison workflow):
``langgraph-checkpoint==4.4.2``. Install:
``pip install langgraph-checkpoint==4.4.2 sentence-transformers==5.7.0``. Set
``BENCH_MODEL_PATH`` (or ``EMBED_MODEL``) to a local embedding model directory;
otherwise ``BAAI/bge-small-en-v1.5`` is used. Missing package, version mismatch,
or missing encoder raises ``EngineUnavailableError`` with exact reproduction
instructions.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from bench.eval.engines.registry import assert_pinned_version, unavailable_error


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
    """Construct an isolated in-memory LangGraph store for harness scoring.

    Missing pinned package or encoder raises ``EngineUnavailableError`` with
    exact install/reproduction steps.
    """
    try:
        from langgraph.store.memory import InMemoryStore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise unavailable_error(
            "langgraph",
            reason=(
                "package 'langgraph-checkpoint' is not installed in this "
                "environment (pinned requirement: langgraph-checkpoint==4.4.2)"
            ),
        ) from exc

    assert_pinned_version("langgraph")

    if embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise unavailable_error(
                "langgraph",
                reason=(
                    "sentence-transformers is required for LangGraph embeddings "
                    "(pinned workflow requirement: sentence-transformers==5.7.0) "
                    "or pass an explicit embedder callable"
                ),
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
