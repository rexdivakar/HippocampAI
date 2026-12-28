"""Blocked Cognee adapter (Phase 67).

Cognee has no verified adapter/API or exact version pin in this repository, and
no local package/services are installed. Building or using this adapter raises
``EngineUnavailableError`` with exact install/credential/reproduction steps; it
never returns fake memories or scores.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.blocked import BlockedCompetitorAdapter


class CogneeAdapter(BlockedCompetitorAdapter):
    """Explicitly blocked Cognee adapter."""

    engine_name = "cognee"


def build() -> Any:
    """Raise ``EngineUnavailableError`` with Cognee reproduction instructions."""
    return CogneeAdapter()


__all__ = ["CogneeAdapter", "build"]
