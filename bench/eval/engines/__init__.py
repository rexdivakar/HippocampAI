"""Pluggable engine adapters for the HippocampAI workbench harness.

The harness drives any object that exposes two methods:

    remember(text, user_id, session_id=None, type="fact", **kwargs) -> memory
        memory.id   : str
        memory.text : str

    recall(query, user_id, k=5, session_id=None) -> list[result]
        result.memory.id   : str
        result.memory.text : str
        result.score       : float

Native engine adapters (lazy-imported -- nothing breaks if the SDK isn't installed):

- ``hippocampai`` -- the local HippocampAI ``MemoryClient`` (default)
- ``mem0`` -- Mem0's ``Memory`` class via ``pip install mem0ai``
- ``zep`` -- Zep Cloud via ``pip install zep-cloud`` (set ``ZEP_API_KEY``)
- ``langgraph`` -- LangGraph in-memory semantic store via ``pip install
  langgraph-checkpoint sentence-transformers``

Controlled local baselines (fairness Track A, same raw records/model/hardware):

- ``dense_qdrant`` -- dense-only Qdrant in-memory nearest-neighbor retrieval
- ``bm25_sparse`` -- sparse-only Okapi BM25 lexical retrieval
- ``dense_sparse_hybrid`` -- dense + BM25 weighted normalized hybrid
- ``raw_history`` -- recency-ordered raw conversation history
- ``no_memory`` -- no-retrieval lower bound
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from typing import Any, Callable


def _build_hippocampai() -> Any:
    from bench.eval.engines.hippocampai import build as build_fn

    return build_fn()


def _build_mem0() -> Any:
    from bench.eval.engines.mem0 import build as build_fn

    return build_fn()


def _build_zep() -> Any:
    from bench.eval.engines.zep import build as build_fn

    return build_fn()


def _build_langgraph() -> Any:
    from bench.eval.engines.langgraph import build as build_fn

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


ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "hippocampai": {
        "label": "HippocampAI (local SDK)",
        "package": "hippocampai",
        "import_name": "hippocampai",
        "deployment": "self-hosted OSS; SQLite-first standalone, Qdrant, optional PG/Redis/Celery",
        "fairness_track": "B_native_memory_engine",
        "native_engine": True,
        "controlled_records": False,
        "notes": "Native memory lifecycle (extraction-free in no-LLM mode, dedupe/updates, lexical+vector).",
    },
    "langgraph": {
        "label": "LangGraph InMemoryStore",
        "package": "langgraph-checkpoint",
        "import_name": "langgraph",
        "deployment": "in-memory local store (volatile; not production Postgres store)",
        "fairness_track": "B_native_memory_engine",
        "native_engine": True,
        "controlled_records": False,
        "notes": "Uses InMemoryStore semantic search; same embedding env overrides.",
    },
    "mem0": {
        "label": "Mem0 OSS",
        "package": "mem0ai",
        "import_name": "mem0",
        "deployment": "OSS extraction memory; requires configured LLM/embedder provider",
        "fairness_track": "B_native_memory_engine",
        "native_engine": True,
        "controlled_records": False,
        "notes": "Extraction may skip turns; skipped turns are tracked as synthetic IDs so misses score honestly.",
    },
    "zep": {
        "label": "Zep Cloud",
        "package": "zep-cloud",
        "import_name": "zep_cloud",
        "deployment": "SaaS Cloud; requires ZEP_API_KEY and network",
        "fairness_track": "B_native_memory_engine",
        "native_engine": True,
        "controlled_records": False,
        "notes": "Separate SaaS label; async graph/fact extraction may need indexing delay.",
    },
    "dense_qdrant": {
        "label": "Qdrant dense-only controlled baseline",
        "package": "qdrant-client",
        "import_name": "qdrant_client",
        "deployment": "in-memory Qdrant collection, cosine, per-user payload filter",
        "fairness_track": "A_controlled_retrieval",
        "native_engine": False,
        "controlled_records": True,
        "notes": "Raw records only; same embedding model; no extraction/graph/reranking.",
    },
    "bm25_sparse": {
        "label": "BM25 sparse-only controlled baseline",
        "package": None,
        "import_name": None,
        "deployment": "built-in pure Python Okapi BM25",
        "fairness_track": "A_controlled_retrieval",
        "native_engine": False,
        "controlled_records": True,
        "notes": "Raw records only; lexical BM25 k1=1.5 b=0.75; no embeddings.",
    },
    "dense_sparse_hybrid": {
        "label": "Dense+BM25 hybrid controlled baseline",
        "package": None,
        "import_name": None,
        "deployment": "built-in normalized weighted score fusion (default 0.5/0.5)",
        "fairness_track": "A_controlled_retrieval",
        "native_engine": False,
        "controlled_records": True,
        "notes": "Same embedding vectors and BM25 index; no extraction/graph/reranking.",
    },
    "raw_history": {
        "label": "Raw conversation-history recency baseline",
        "package": None,
        "import_name": None,
        "deployment": "built-in recency-ordered raw turn list",
        "fairness_track": "A_controlled_retrieval",
        "native_engine": False,
        "controlled_records": True,
        "notes": "Query-independent last-k history; tests value of retrieval vs context stuffing.",
    },
    "no_memory": {
        "label": "No-memory lower bound",
        "package": None,
        "import_name": None,
        "deployment": "built-in no-op store",
        "fairness_track": "A_controlled_retrieval",
        "native_engine": False,
        "controlled_records": True,
        "notes": "Returns no records; sanity lower bound for metrics.",
    },
}

# Engine name -> zero-arg factory. Add a row to register a new engine.
ENGINES: dict[str, Callable[[], Any]] = {
    "hippocampai": _build_hippocampai,
    "langgraph": _build_langgraph,
    "mem0": _build_mem0,
    "zep": _build_zep,
    "dense_qdrant": _build_dense_qdrant,
    "bm25_sparse": _build_bm25,
    "dense_sparse_hybrid": _build_hybrid,
    "raw_history": _build_raw_history,
    "no_memory": _build_no_memory,
}


def _distribution_version(package: str | None) -> str | None:
    if not package:
        return None
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def engine_availability() -> dict[str, dict[str, Any]]:
    """Report honest availability/version metadata for every registered engine.

    Availability is determined from import specs without importing optional SDKs
    or requiring credentials. Credentialed engines (Zep Cloud, provider-backed
    Mem0) may still require configuration even when the package is installed.
    """
    status: dict[str, dict[str, Any]] = {}
    for name, spec in ENGINE_SPECS.items():
        package = spec.get("package")
        import_name = spec.get("import_name")
        available = (
            True if not import_name else importlib.util.find_spec(str(import_name)) is not None
        )
        version = _distribution_version(package)
        status[name] = {
            "label": spec.get("label"),
            "package": package,
            "package_version": version,
            "available": bool(available),
            "deployment": spec.get("deployment"),
            "fairness_track": spec.get("fairness_track"),
            "native_engine": bool(spec.get("native_engine")),
            "controlled_records": bool(spec.get("controlled_records")),
            "notes": spec.get("notes"),
            "requires_credentials": name == "zep"
            or (name == "mem0" and bool(import_name)),
        }
    return status


def build_engine(name: str) -> Any:
    """Build a harness-compatible client for the named engine."""
    name = name.lower()
    if name not in ENGINES:
        raise ValueError(
            f"Unknown engine '{name}'. Choices: {sorted(ENGINES)}. "
            f"Add a new one in bench/eval/engines/."
        )
    engine = ENGINES[name]()
    spec = ENGINE_SPECS.get(name, {})
    attrs = {
        "engine_name": name,
        "package_name": spec.get("package") or getattr(engine, "package_name", None),
        "package_version": getattr(engine, "package_version", None)
        or _distribution_version(spec.get("package")),
    }
    metadata = {
        "label": spec.get("label"),
        "deployment": spec.get("deployment"),
        "fairness_track": spec.get("fairness_track"),
        "native_engine": spec.get("native_engine"),
        "controlled_records": spec.get("controlled_records"),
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
