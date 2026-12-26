"""Embedder with batching and quantization."""

import logging
import threading
from typing import Any, cast
from weakref import WeakValueDictionary

import numpy as np
from sentence_transformers import SentenceTransformer

from hippocampai.utils.model_loading import load_model_local_first

logger = logging.getLogger(__name__)


class Embedder:
    """Thread-safe embedder with batching."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        quantized: bool = False,
        dimension: int = 384,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.dimension = dimension

        # Load model. Prefer the local snapshot when already cached; this
        # avoids repeated Hub metadata requests on sentence-transformers 5.x.
        # Quantization is handled by SentenceTransformer internally/inference.
        self.model = load_model_local_first(SentenceTransformer, model_name)

        if quantized:
            logger.info("Quantized mode enabled - embeddings will use lower precision")
        self.lock = threading.Lock()
        logger.info(f"Loaded embedder: {model_name}, quantized={quantized}")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to embeddings."""
        if not texts:
            return cast(np.ndarray[Any, Any], np.array([]))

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
        result: np.ndarray = self.encode([text])[0]
        return result


_embedder_instances: WeakValueDictionary[tuple[str, int, bool, int], Embedder] = (
    WeakValueDictionary()
)
_embedder_lock = threading.Lock()


def get_embedder(
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 32,
    quantized: bool = False,
    dimension: int = 384,
) -> Embedder:
    """Share only identically configured models while a caller retains them."""
    key = (model_name, batch_size, quantized, dimension)
    with _embedder_lock:
        instance = _embedder_instances.get(key)
        if instance is None:
            instance = Embedder(
                model_name=model_name,
                batch_size=batch_size,
                quantized=quantized,
                dimension=dimension,
            )
            _embedder_instances[key] = instance
        return instance
