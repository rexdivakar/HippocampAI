"""Blocked Letta adapter (Phase 67).

Letta has no verified adapter/API or exact version pin in this repository, and
no local package/runtime is installed. Building or using this adapter raises
``EngineUnavailableError`` with exact install/credential/reproduction steps; it
never returns fake memories or scores.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.blocked import BlockedCompetitorAdapter


class LettaAdapter(BlockedCompetitorAdapter):
    """Explicitly blocked Letta adapter (formerly MemGPT)."""

    engine_name = "letta"


def build() -> Any:
    """Raise ``EngineUnavailableError`` with Letta reproduction instructions."""
    return LettaAdapter()


__all__ = ["LettaAdapter", "build"]
