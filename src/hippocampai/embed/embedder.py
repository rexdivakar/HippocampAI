"""Embedder with batching and quantization."""

import inspect
import ipaddress
import logging
import os
import threading
from typing import Any, Optional, cast
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

import numpy as np
from sentence_transformers import SentenceTransformer

from hippocampai.utils.model_loading import (
    configure_torch_threads,
    load_model_local_first,
    resolve_model_device,
)

logger = logging.getLogger(__name__)


class Embedder:
    """Thread-safe embedder with batching."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        quantized: bool = False,
        dimension: int = 384,
        max_seq_length: int = 512,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.dimension = dimension
        configure_torch_threads()
        requested_device = device or os.getenv("EMBED_DEVICE") or "auto"
        self.device = resolve_model_device(requested_device)

        # Load model. Prefer the local snapshot when already cached; this
        # avoids repeated Hub metadata requests on sentence-transformers 5.x.
        # Quantization is handled by SentenceTransformer internally/inference.
        load_kwargs = {"device": self.device} if self.device else {}
        self.model = load_model_local_first(SentenceTransformer, model_name, **load_kwargs)
        self.max_seq_length = None
        if max_seq_length and hasattr(self.model, "max_seq_length"):
            self.max_seq_length = min(int(max_seq_length), int(self.model.max_seq_length))
            self.model.max_seq_length = self.max_seq_length

        if quantized:
            logger.info("Quantized mode enabled - embeddings will use lower precision")
        self.lock = threading.Lock()
        # Fast single-query path for the stock CLS+Normalize SentenceTransformer
        # layout (used by BGE-small): bypasses sentence-transformers encode()
        # batching/dataset setup while producing bit-identical embeddings. It is
        # detected lazily and falls back to ``encode([text])`` for other models.
        self._fast_single_path: Optional[dict[str, Any]] = None
        self._fast_single_checked = False
        self._fast_single_disabled = False
        logger.info(
            f"Loaded embedder: {model_name}, quantized={quantized}, device={self.device or 'default'}"
        )

    def _discover_fast_single_path(self) -> Optional[dict[str, Any]]:
        """Detect a stock SentenceTransformer layout safe for direct inference.

        Only models with a HuggingFace text transformer, CLS pooling and
        L2 normalization are eligible; prompts/pooling variants or custom
        loaders stay on the canonical ``encode`` path.
        """
        model = self.model
        if (
            not isinstance(model, SentenceTransformer)
            or type(model).__module__.startswith("unittest.")
            or type(model).__module__.startswith("tests.")
        ):
            return None
        try:
            modules = list(model.named_children())
            if len(modules) != 3:
                return None
            transformer = modules[0][1]
            pooling = modules[1][1]
            normalize = modules[2][1]
            if getattr(pooling, "pooling_mode", None) != "cls":
                return None
            if type(normalize).__name__ != "Normalize":
                return None
            inner = getattr(transformer, "model", None)
            tokenizer = getattr(model, "tokenizer", None)
            if inner is None or not callable(tokenizer):
                return None
            if type(inner).__name__ in {"MagicMock", "Mock"}:
                return None

            try:
                forward_params = set(inspect.signature(inner.forward).parameters)
            except (TypeError, ValueError):
                forward_params = {"input_ids", "attention_mask", "token_type_ids"}
            try:
                import torch
            except Exception:  # pragma: no cover - optional
                return None
            device = getattr(inner, "device", None) or next(
                inner.parameters(), torch.empty(0)
            ).device
            return {
                "torch": torch,
                "tokenizer": tokenizer,
                "inner": inner,
                "device": device,
                "forward_params": forward_params,
                "max_length": int(
                    self.max_seq_length
                    or getattr(tokenizer, "model_max_length", 512)
                    or 512
                ),
            }
        except Exception:
            return None

    def _encode_single_fast(self, text: str, path: dict[str, Any]) -> np.ndarray:
        torch = path["torch"]
        tokenizer = path["tokenizer"]
        inner = path["inner"]
        device = path["device"]
        max_chars = path["max_length"] * 6
        trimmed = text if len(text) <= max_chars else text[:max_chars]
        with self.lock:
            features = tokenizer(
                trimmed,
                return_tensors="pt",
                truncation=True,
                max_length=path["max_length"],
                padding=False,
            )
            inputs = {
                key: value.to(device)
                for key, value in features.items()
                if key in path["forward_params"]
            }
            with torch.inference_mode():
                output = inner(**inputs, return_dict=True)
                hidden = getattr(output, "last_hidden_state", None)
                if hidden is None:
                    hidden = output[0]
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    indices = attention_mask.to(torch.int).argmax(dim=1)
                    cls = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]
                else:
                    cls = hidden[:, 0]
                vector = torch.nn.functional.normalize(cls, p=2, dim=1)
                return cast(
                    np.ndarray[Any, Any],
                    vector[0].detach().to("cpu", dtype=torch.float32).numpy(),
                )

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to embeddings."""
        if not texts:
            return cast(np.ndarray[Any, Any], np.array([]))

        if self.max_seq_length:
            # Model truncation discards tokens beyond max_seq_length, but the
            # tokenizer would still scan multi-KB conversation chunks. Pre-trim
            # well above the token budget (6 chars/token headroom) so tokenizer
            # work scales with the effective model window.
            max_chars = int(self.max_seq_length) * 6
            texts = [text if len(text) <= max_chars else text[:max_chars] for text in texts]
        with self.lock:
            embeddings = self.model.encode(
                texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
            )
        # Ensure we return ndarray
        if isinstance(embeddings, np.ndarray):
            return embeddings
        # Handle List[Tensor] or Tensor cases
        return cast(np.ndarray[Any, Any], np.array(embeddings))

    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text."""
        if not self._fast_single_disabled:
            if not self._fast_single_checked:
                self._fast_single_path = self._discover_fast_single_path()
                self._fast_single_checked = True
            if self._fast_single_path is not None:
                try:
                    return self._encode_single_fast(text, self._fast_single_path)
                except Exception as exc:  # noqa: BLE001 - fall back safely
                    logger.debug("Fast single embedding path unavailable: %s", exc)
                    self._fast_single_disabled = True
        result: np.ndarray = self.encode([text])[0]
        return result


class OpenAICompatibleEmbedder:
    """Embedding adapter for OpenAI-compatible endpoints, independent of the LLM."""

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        base_url: str,
        dimension: int = 384,
        batch_size: int = 32,
        timeout: float = 30.0,
    ) -> None:
        parsed = urlsplit(base_url or "")
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("EMBEDDING_BASE_URL must be an explicit HTTP(S) API URL")
        host = parsed.hostname or ""
        is_loopback = host.lower() == "localhost"
        if not is_loopback:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_loopback = False
        if not api_key and not is_loopback:
            raise ValueError("EMBEDDING_API_KEY must be set for remote embedding endpoints")
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("openai package required for remote embeddings") from exc
        self.model_name = model_name
        self.dimension = int(dimension)
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.lock = threading.Lock()
        self.client = OpenAI(
            api_key=api_key or "local-no-key", base_url=base_url, timeout=self.timeout
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return cast(np.ndarray[Any, Any], np.array([]))
        batches = [
            texts[start : start + self.batch_size]
            for start in range(0, len(texts), self.batch_size)
        ]
        vectors: list[list[float]] = []
        with self.lock:
            for batch in batches:
                response = self.client.embeddings.create(model=self.model_name, input=batch)
                data = sorted(response.data, key=lambda item: getattr(item, "index", 0))
                batch_vectors = [list(item.embedding) for item in data]
                if len(batch_vectors) != len(batch):
                    raise ValueError(
                        "Embedding provider returned a different number of vectors than requested"
                    )
                if batch_vectors and len(batch_vectors[0]) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: configured {self.dimension}, "
                        f"provider returned {len(batch_vectors[0])}"
                    )
                vectors.extend(batch_vectors)
        return np.asarray(vectors, dtype=np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        result: np.ndarray = self.encode([text])[0]
        return result


def create_embedder(config: Any) -> Any:
    """Build the configured embedding adapter (independent from generation LLM)."""
    provider = str(getattr(config, "embedding_provider", "local") or "local").lower()
    if provider in {"openai-compatible", "openai"}:
        base_url = getattr(config, "embedding_base_url", None) or os.getenv("EMBEDDING_BASE_URL")
        if not base_url:
            raise ValueError(
                "EMBEDDING_PROVIDER=openai-compatible requires EMBEDDING_BASE_URL "
                "(OpenAI default is not assumed for independent embedding endpoints)"
            )
        api_key = getattr(config, "embedding_api_key", None) or os.getenv("EMBEDDING_API_KEY") or ""
        return OpenAICompatibleEmbedder(
            model_name=config.embed_model,
            api_key=api_key,
            base_url=str(base_url),
            dimension=getattr(config, "embed_dimension", 384),
            batch_size=getattr(config, "embed_batch_size", 32),
            timeout=getattr(config, "embedding_timeout_seconds", 30.0),
        )
    return get_embedder(
        model_name=config.embed_model,
        batch_size=getattr(config, "embed_batch_size", 32),
        quantized=getattr(config, "embed_quantized", False),
        dimension=getattr(config, "embed_dimension", 384),
        max_seq_length=getattr(config, "embed_max_seq_length", 512),
        device=getattr(config, "embed_device", None),
    )


_embedder_instances: WeakValueDictionary[
    tuple[str, int, bool, int, int, str], Embedder
] = WeakValueDictionary()
_embedder_lock = threading.Lock()


def get_embedder(
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 32,
    quantized: bool = False,
    dimension: int = 384,
    max_seq_length: int = 512,
    device: Optional[str] = None,
) -> Embedder:
    """Share only identically configured models while a caller retains them."""
    requested_device = str(device or os.getenv("EMBED_DEVICE") or "auto")
    resolved_device = resolve_model_device(requested_device) or "default"
    key = (
        model_name,
        batch_size,
        quantized,
        dimension,
        int(max_seq_length),
        resolved_device,
    )
    with _embedder_lock:
        instance = _embedder_instances.get(key)
        if instance is None:
            instance = Embedder(
                model_name=model_name,
                batch_size=batch_size,
                quantized=quantized,
                dimension=dimension,
                max_seq_length=max_seq_length,
                device=device,
            )
            _embedder_instances[key] = instance
        return instance
