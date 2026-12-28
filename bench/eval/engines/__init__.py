"""Pluggable engine adapters for the HippocampAI workbench harness.

The harness drives any object that exposes two methods:

    remember(text, user_id, session_id=None, type="fact", **kwargs) -> memory
        memory.id   : str
        memory.text : str

    recall(query, user_id, k=5, session_id=None) -> list[result]
        result.memory.id   : str
        result.memory.text : str
        result.score       : float

All version pins, fairness tracks, required env and honest availability metadata
live in :mod:`bench.eval.engines.registry`. Run
``python -m bench.eval.engines status`` for machine-readable JSON statuses
(exit 0 even when engines are BLOCKED). Blocked engines raise
:class:`EngineUnavailableError` with exact install/credential/reproduction
instructions and never return fake memories or scores.

Native engine adapters (lazy-imported -- nothing breaks if the SDK isn't installed):

- ``hippocampai`` -- local HippocampAI ``MemoryClient`` default config (no LLM)
- ``hippocampai_optimized`` -- local HippocampAI production-preset retrieval
  config with LLM/cloud disabled
- ``mem0`` -- Mem0 OSS ``Memory`` via pinned ``mem0ai==2.2.1`` (provider config
  or ``OPENAI_API_KEY`` required)
- ``zep`` -- Zep Cloud via pinned ``zep-cloud==4.2.0`` (``ZEP_API_KEY`` required)
- ``langgraph`` -- LangGraph in-memory semantic store via pinned
  ``langgraph-checkpoint==4.4.2`` + ``sentence-transformers==5.7.0``
- ``graphiti`` -- Graphiti OSS on Neo4j, registered **blocked-unverified**
  (``graphiti-core==1.0.1`` pin exists, API unverified locally; raises)
- ``letta``, ``memos``, ``cognee``, ``supermemory`` -- official package names
  recorded, pin/API **blocked-unverified** locally; raise
  ``EngineUnavailableError``

Controlled local baselines (fairness Track A, same raw records/model/hardware):

- ``dense_qdrant`` -- dense-only Qdrant in-memory nearest-neighbor retrieval
- ``bm25_sparse`` -- sparse-only Okapi BM25 lexical retrieval
- ``dense_sparse_hybrid`` -- dense + BM25 weighted normalized hybrid
- ``raw_history`` -- recency-ordered raw conversation history
- ``no_memory`` -- no-retrieval lower bound
"""

from __future__ import annotations

from typing import Any, Callable

from bench.eval.engines.registry import (
    ENGINE_PINS,
    ENGINE_SPECS,
    FAIRNESS_TRACKS,
    PACKAGE_PINS,
    STATUS_AVAILABLE,
    STATUS_BLOCKED,
    TRACK_A_CONTROLLED,
    TRACK_A_ENGINES,
    TRACK_B_ENGINES,
    TRACK_B_NATIVE,
    WORKLOAD_PROTOCOL,
    EngineUnavailableError,
    comparison_protocol,
    engine_availability,
)


def _build_hippocampai() -> Any:
    from bench.eval.engines.hippocampai import build as build_fn

    return build_fn()


def _build_hippocampai_optimized() -> Any:
    from bench.eval.engines.hippocampai import build_optimized as build_fn

    return build_fn()


def _build_mem0() -> Any:
    from bench.eval.engines.mem0 import build as build_fn

    return build_fn()


def _build_zep() -> Any:
    from bench.eval.engines.zep import build as build_fn

    return build_fn()


def _build_graphiti() -> Any:
    from bench.eval.engines.graphiti import build as build_fn

    return build_fn()


def _build_langgraph() -> Any:
    from bench.eval.engines.langgraph import build as build_fn

    return build_fn()


def _build_letta() -> Any:
    from bench.eval.engines.letta import build as build_fn

    return build_fn()


def _build_memos() -> Any:
    from bench.eval.engines.memos import build as build_fn

    return build_fn()


def _build_cognee() -> Any:
    from bench.eval.engines.cognee import build as build_fn

    return build_fn()


def _build_supermemory() -> Any:
    from bench.eval.engines.supermemory import build as build_fn

    return build_fn()


def _build_dense_qdrant() -> Any:
    from bench.eval.engines.baselines import build_dense_qdrant as build_fn

    return build_fn()


def _build_bm25() -> Any:
    from bench.eval.engines.baselines import build_bm25 as build_fn

    return build_fn()


def _build_hybrid() -> Any:
    from bench.eval.engines.baselines import build_hybrid as build_fn

    return build_fn()


def _build_raw_history() -> Any:
    from bench.eval.engines.baselines import build_raw_history as build_fn

    return build_fn()


def _build_no_memory() -> Any:
    from bench.eval.engines.baselines import build_no_memory as build_fn

    return build_fn()


# Engine name -> zero-arg factory. Add a row to registry.ENGINE_SPECS and here.
ENGINES: dict[str, Callable[[], Any]] = {
    "hippocampai": _build_hippocampai,
    "hippocampai_optimized": _build_hippocampai_optimized,
    "langgraph": _build_langgraph,
    "mem0": _build_mem0,
    "zep": _build_zep,
    "graphiti": _build_graphiti,
    "letta": _build_letta,
    "memos": _build_memos,
    "cognee": _build_cognee,
    "supermemory": _build_supermemory,
    "dense_qdrant": _build_dense_qdrant,
    "bm25_sparse": _build_bm25,
    "dense_sparse_hybrid": _build_hybrid,
    "raw_history": _build_raw_history,
    "no_memory": _build_no_memory,
}


def build_engine(name: str) -> Any:
    """Build a harness-compatible client for the named engine.

    Unavailable/blocked engines raise ``EngineUnavailableError`` from their
    builder with exact pin/install/credential/reproduction instructions. No
    mock or substituted competitor is ever returned.
    """
    name = name.lower()
    if name not in ENGINES:
        raise ValueError(
            f"Unknown engine '{name}'. Choices: {sorted(ENGINES)}. "
            f"Add a new one in bench/eval/engines/registry.py and __init__.py."
        )
    engine = ENGINES[name]()
    spec = ENGINE_SPECS.get(name, {})
    package = spec.get("package")
    package_version = getattr(engine, "package_version", None)
    if package_version is None and package:
        from bench.eval.engines.registry import _distribution_version

        package_version = _distribution_version(str(package))
    attrs = {
        "engine_name": name,
        "package_name": package or getattr(engine, "package_name", None),
        "package_version": package_version,
    }
    metadata = {
        "label": spec.get("label"),
        "deployment": spec.get("deployment"),
        "infrastructure": spec.get("infrastructure"),
        "fairness_track": spec.get("fairness_track"),
        "native_engine": spec.get("native_engine"),
        "controlled_records": spec.get("controlled_records"),
        "config_variant": spec.get("config_variant"),
        "pin": spec.get("pin"),
        "pin_status": spec.get("pin_status"),
        "required_env": list(spec.get("required_env") or []),
        "expected_index_delay_s": spec.get("expected_index_delay_s"),
        "index_delay_env": spec.get("index_delay_env"),
        "notes": spec.get("notes"),
        **getattr(engine, "engine_metadata", {}),
    }
    for key, value in attrs.items():
        if getattr(engine, key, None) is None:
            try:
                setattr(engine, key, value)
            except Exception:  # noqa: BLE001 - exotic SDK objects may disallow attributes
                pass
    try:
        engine.engine_metadata = metadata
    except Exception:  # noqa: BLE001
        pass
    return engine


__all__ = [
    "ENGINE_PINS",
    "ENGINE_SPECS",
    "ENGINES",
    "EngineUnavailableError",
    "FAIRNESS_TRACKS",
    "PACKAGE_PINS",
    "STATUS_AVAILABLE",
    "STATUS_BLOCKED",
    "TRACK_A_CONTROLLED",
    "TRACK_A_ENGINES",
    "TRACK_B_ENGINES",
    "TRACK_B_NATIVE",
    "WORKLOAD_PROTOCOL",
    "build_engine",
    "comparison_protocol",
    "engine_availability",
]
