"""Zep/Graphiti open-source engine adapter for the isolated memory comparison."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from types import UnionType
from typing import Any, Union, get_args, get_origin

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig, ModelSize
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config import SearchMethod, SearchScope
from pydantic import BaseModel
from pydantic_core import PydanticUndefined


def _empty_value(annotation: Any) -> Any:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _empty_model(annotation)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        values = list(annotation)
        return values[0] if values else None
    origin = get_origin(annotation)
    if origin in (list, set, tuple):
        return []
    if origin is dict:
        return {}
    if origin in (Union, UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if not args:
            return None
        return _empty_value(args[0])
    if annotation is str:
        return ""
    if annotation is bool:
        return False
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    if annotation is datetime:
        return datetime.now(timezone.utc).isoformat()
    return None


def _empty_model(model: type[BaseModel]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        if field.default is not PydanticUndefined:
            output[name] = field.default
        elif field.default_factory is not None:
            output[name] = field.default_factory()  # type: ignore[call-arg]
        else:
            output[name] = _empty_value(field.annotation)
    return output


class _EmptyExtractionLLM(LLMClient):
    """Deterministic no-LLM mode: store episodes without LLM extraction."""

    def __init__(self) -> None:
        super().__init__(LLMConfig(api_key="unused-local", model="no-llm"))

    async def _generate_response(
        self,
        messages: list[Any],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 0,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
    ) -> dict[str, Any]:
        if response_model is None:
            return {}
        if response_model.__name__ == "SummarizedEntity":
            return _empty_model(response_model)
        return _empty_model(response_model)


class _LocalEmbedder(EmbedderClient):
    def __init__(self, model_path: str, dimension: int = 384) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_path, device="cpu")
        self.dimension = dimension

    async def create(self, input_data: Any) -> list[float]:
        if isinstance(input_data, str):
            vector = self.model.encode(input_data, normalize_embeddings=True)
            return [float(x) for x in vector[: self.dimension]]
        if isinstance(input_data, (list, tuple)) and input_data and isinstance(input_data[0], str):
            batch = self.model.encode(
                list(input_data), normalize_embeddings=True, show_progress_bar=False
            )
            return [float(x) for x in batch[0][: self.dimension]]
        return [0.0] * self.dimension

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        if not input_data_list:
            return []
        batch = self.model.encode(
            input_data_list, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(x) for x in row[: self.dimension]] for row in batch]


class _NoopCrossEncoder(CrossEncoderClient):
    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(passage, 0.0) for passage in passages]


class GraphitiBackend:
    """Zep's Graphiti engine against local Neo4j with deterministic no-LLM extraction."""

    def __init__(self) -> None:
        from graphiti_core.llm_client import LLMRuntime, LLMTransport

        driver = Neo4jDriver(
            uri=os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687"),
            user=os.environ.get("NEO4J_USER", "neo4j"),
            password=os.environ.get("NEO4J_PASSWORD", "ci-local-password"),
        )
        embedder = _LocalEmbedder(os.environ["BENCH_MODEL_PATH"], 384)
        transport = LLMTransport(_EmptyExtractionLLM())
        runtime = LLMRuntime(model=transport.model("no-llm"))
        self.client = Graphiti(
            graph_driver=driver,
            embedder=embedder,
            cross_encoder=_NoopCrossEncoder(),
            llm_runtime=runtime,
            store_raw_episode_content=True,
        )
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self._run(self.client.build_indices_and_constraints())

    def _run(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def add(self, user: str, text: str) -> None:
        self._run(
            self.client.add_episode(
                name=f"{user}-{uuid.uuid4().hex[:12]}",
                episode_body=text,
                source_description="memory comparison",
                reference_time=datetime.now(timezone.utc),
                source=EpisodeType.message,
                group_id=user,
            )
        )

    def search(self, user: str, query: str, k: int) -> list[str]:
        results = self._run(
            self.client.search(
                query,
                group_ids=[user],
                scope=SearchScope.episodes,
                search_methods=[SearchMethod.bm25],
                limit=k,
            )
        )
        return [str(episode.content) for episode in results.episodes][:k]
