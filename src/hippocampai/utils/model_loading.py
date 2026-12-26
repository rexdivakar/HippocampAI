"""Helpers for loading local embedding/reranker models without needless Hub calls."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def is_model_cached(model_name: str) -> bool:
    """Return True when *model_name* is a local directory or cached HF repo snapshot."""
    if not model_name:
        return False
    candidate = Path(model_name).expanduser()
    if candidate.is_dir() and (candidate / "config.json").is_file():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - optional dependency casing
        return False
    try:
        cached = try_to_load_from_cache(repo_id=model_name, filename="config.json")
    except Exception:  # noqa: BLE001
        return False
    return isinstance(cached, str)


def load_model_local_first(loader: Any, model_name: str, **kwargs: Any) -> Any:
    """Load a sentence-transformers model from local cache first.

    Version 5.x checks the Hub for tokenizer chat-template metadata on every
    load even when weights are present. Passing ``local_files_only=True`` for
    an already-cached model avoids repeat network requests and Hub rate-limits.
    If local-only loading fails, fall back to normal load/download behavior.
    """
    if is_model_cached(model_name):
        try:
            return loader(model_name, local_files_only=True, **kwargs)
        except TypeError:
            # Lightweight/custom loaders may not accept local_files_only.
            return loader(model_name, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Local-only load failed for %s (%s); retrying normal model load",
                model_name,
                type(exc).__name__,
            )
    return loader(model_name, **kwargs)
