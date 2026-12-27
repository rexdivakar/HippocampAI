"""HippocampAI engine adapter -- the reference / default for the workbench harness.

The ``MemoryClient`` already exposes ``remember(text, user_id, ...)`` returning a
``Memory`` with ``.id``/``.text`` and ``recall(query, user_id, k=)`` returning a
list of ``RetrievalResult`` with ``.memory`` and ``.score``. No translation needed
-- this module constructs the client with the ingestion LLM disabled so the
evaluation isolates memory retrieval, matching ``run_eval --no-qa`` semantics.
"""

from __future__ import annotations

from typing import Any


def build() -> Any:
    """Return a configured :class:`hippocampai.MemoryClient` (no ingestion LLM)."""
    from hippocampai import MemoryClient
    from hippocampai.config import Config

    return MemoryClient(
        config=Config(_env_file=None),
        llm_provider="none",
        allow_cloud=False,
    )
