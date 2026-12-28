"""Helpers for loading local embedding/reranker models without needless Hub calls."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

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


def resolve_model_device(requested: Optional[str] = None) -> Optional[str]:
    """Resolve an explicit or automatic torch device without breaking CPU hosts.

    ``auto``/unset selects Apple MPS or CUDA when available; otherwise returns
    ``None`` so sentence-transformers keeps its default CPU placement.
    """
    value = str(requested or "").strip().lower()
    if value in {"", "auto"}:
        try:
            import torch

            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # noqa: BLE001
            return None
        return None
    return value


def configure_torch_threads(requested: int | None = None) -> int | None:
    """Bound PyTorch CPU threads for stable low-latency single-query inference.

    Many-core defaults can create scheduling variance (high p95) for small
    sentence-transformer batches. ``TORCH_NUM_THREADS`` overrides the default
    (1 thread by default, capped by available CPUs). Returns the applied thread count or
    ``None`` when torch is unavailable.
    """
    try:
        import torch
    except Exception:  # pragma: no cover - optional
        return None
    env_value = os.getenv("TORCH_NUM_THREADS")
    if requested is None:
        try:
            requested = int(env_value) if env_value is not None else 1
        except ValueError:
            requested = 1
    available = os.cpu_count() or 1
    threads = max(1, min(int(requested), available))
    try:
        torch.set_num_threads(threads)
    except Exception:  # noqa: BLE001
        return None
    return threads
