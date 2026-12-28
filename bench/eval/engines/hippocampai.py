"""HippocampAI engine adapters -- reference/default and optimized configs.

The ``MemoryClient`` already exposes ``remember(text, user_id, ...)`` returning a
``Memory`` with ``.id``/``.text`` and ``recall(query, user_id, k=)`` returning a
list of ``RetrievalResult`` with ``.memory`` and ``.score``. No translation needed
-- these builders construct the client with the ingestion/answer LLM disabled so
the evaluation isolates memory retrieval, matching ``run_eval --no-qa`` semantics.

Two Track B configurations are registered:

- ``hippocampai`` -- existing default local config (balanced defaults, SQLite +
  Qdrant local stack, extraction disabled).
- ``hippocampai_optimized`` -- documented 'production' preset retrieval
  parameters (hnsw_m=64, ef_construction=512, ef_search=256, top_k_qdrant=500,
  top_k_final=50, weights 0.50/0.30/0.10/0.10) while forcing
  ``LLM_PROVIDER=none`` and ``ALLOW_CLOUD=false`` so it is a fair retrieval
  configuration ablation against the default config.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.registry import unavailable_error


def _build_client(config_kwargs: dict[str, Any] | None = None) -> Any:
    try:
        from hippocampai import MemoryClient
        from hippocampai.config import Config
    except ImportError as exc:
        raise unavailable_error(
            "hippocampai",
            reason=(
                "local hippocampai package is not installed in this environment; "
                "install the editable checkout with its pinned dependencies"
            ),
        ) from exc

    kwargs: dict[str, Any] = {"_env_file": None}
    if config_kwargs:
        kwargs.update(config_kwargs)
    return MemoryClient(
        config=Config(**kwargs),
        llm_provider="none",
        allow_cloud=False,
    )


def build() -> Any:
    """Return a configured default :class:`hippocampai.MemoryClient` (no LLM)."""
    return _build_client()


def build_optimized() -> Any:
    """Return a no-LLM client using production-preset retrieval parameters."""
    return _build_client(
        {
            "llm_provider": "none",
            "allow_cloud": False,
            "hnsw_m": 64,
            "ef_construction": 512,
            "ef_search": 256,
            "top_k_qdrant": 500,
            "top_k_final": 50,
            "weight_sim": 0.50,
            "weight_rerank": 0.30,
            "weight_recency": 0.10,
            "weight_importance": 0.10,
        }
    )
