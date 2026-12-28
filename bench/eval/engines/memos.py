"""Blocked MemOS adapter (Phase 67).

MemOS (MemTensor) is distributed on PyPI as ``MemoryOS`` (not the unrelated
PyPI ``memos`` package). No exact version pin or verified adapter/API exists
locally, so building or using this adapter raises ``EngineUnavailableError``
with exact install/credential/reproduction instructions; it never returns fake
memories or scores.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.blocked import BlockedCompetitorAdapter


class MemOSAdapter(BlockedCompetitorAdapter):
    """Explicitly blocked MemOS adapter."""

    engine_name = "memos"


# Convenience alias for callers that spell the product name MemOS.
MemOS = MemOSAdapter


def build() -> Any:
    """Raise ``EngineUnavailableError`` with MemOS reproduction instructions."""
    return MemOSAdapter()


__all__ = ["MemOS", "MemOSAdapter", "build"]
