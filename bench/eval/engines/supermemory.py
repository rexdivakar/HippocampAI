"""Blocked Supermemory adapter (Phase 67).

Supermemory has no verified adapter/API or exact version pin in this repository,
and no package/API credentials are installed locally. Building or using this
adapter raises ``EngineUnavailableError`` with exact install/credential/
reproduction steps; it never returns fake memories or scores. Hosted SaaS and
any OSS deployment must remain separate labels.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.blocked import BlockedCompetitorAdapter


class SupermemoryAdapter(BlockedCompetitorAdapter):
    """Explicitly blocked Supermemory adapter."""

    engine_name = "supermemory"


# Convenience alias for capitalization variants.
SuperMemoryAdapter = SupermemoryAdapter


def build() -> Any:
    """Raise ``EngineUnavailableError`` with Supermemory reproduction instructions."""
    return SupermemoryAdapter()


__all__ = ["SuperMemoryAdapter", "SupermemoryAdapter", "build"]
