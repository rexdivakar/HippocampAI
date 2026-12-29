"""CrossEncoder reranker with caching, bounded concurrency and deadlines."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

from sentence_transformers import CrossEncoder

from hippocampai.utils.cache import get_cache
from hippocampai.utils.model_loading import (
    configure_torch_threads,
    load_model_local_first,
    resolve_model_device,
)

logger = logging.getLogger(__name__)


class RerankTimeoutError(TimeoutError):
    """Raised when a rerank request cannot complete within its deadline."""


class Reranker:
    """Lazy, bounded-concurrency cross-encoder reranker.

    The model is loaded on first use (or via explicit readiness preloading).
    Prediction is batched, optionally device-aware (``RERANK_DEVICE``) and
    guarded by a bounded semaphore so concurrent queries do not overload
    CPU/GPU memory. Requests can be bounded by pair count, pair text length and
    deadline; exhausted deadlines fall back to the caller's pre-rerank order.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        cache_ttl: int = 86400,
        *,
        batch_size: int = 32,
        concurrency: int = 1,
        device: Optional[str] = None,
        queue_timeout_ms: float = 50.0,
        max_pair_tokens: int = 128,
        preload: bool = False,
        backend: str = "torch",
        int8: bool = False,
        max_query_chars: Optional[int] = None,
        fast_max_length: Optional[int] = None,
    ):
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()
        self.cache = get_cache(ttl=cache_ttl)
        self.batch_size = max(1, int(batch_size))
        self.concurrency = max(1, int(concurrency))
        requested_device = device or os.getenv("RERANK_DEVICE") or "auto"
        self.device = resolve_model_device(requested_device)
        self.queue_timeout_ms = max(0.0, float(queue_timeout_ms))
        self.max_pair_tokens = max(16, int(max_pair_tokens))
        if max_query_chars is None:
            env_query = os.getenv("RERANK_MAX_QUERY_CHARS")
            max_query_chars = int(env_query) if env_query else 160
        self.max_query_chars = max(0, int(max_query_chars))
        self.fast_max_length = (
            max(16, int(fast_max_length)) if fast_max_length is not None else None
        )
        self.backend = str(backend or "torch").lower()
        self.int8 = bool(int8)
        self._semaphore = threading.BoundedSemaphore(self.concurrency)
        self._executor_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._ready = False
        self._load_ms: Optional[float] = None
        # Lazily detected direct-tokenizer path for stock CrossEncoder models.
        self._fast_path: Optional[dict[str, Any]] = None
        self._fast_checked = False
        self._fast_disabled = False
        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "calls": 0,
            "candidate_pairs": 0,
            "predict_pairs": 0,
            "cache_hits": 0,
            "timeouts": 0,
            "abandoned": 0,
            "inflight": 0,
            "predict_ms": 0.0,
            "load_ms": 0.0,
            "max_observed_pairs": 0,
        }
        if preload:
            self.preload()
        logger.info("Configured lazy reranker: %s", model_name)

    @property
    def is_ready(self) -> bool:
        return bool(self._ready and self._model is not None)

    @property
    def model(self):
        if self._model is None:
            started = time.perf_counter()
            with self._load_lock:
                if self._model is None:
                    configure_torch_threads()
                    kwargs = {"device": self.device} if self.device else {}
                    if self.backend in {"onnx", "openvino"}:
                        kwargs["backend"] = self.backend
                    try:
                        self._model = load_model_local_first(
                            CrossEncoder, self.model_name, **kwargs
                        )
                    except Exception as exc:  # noqa: BLE001
                        if self.backend != "torch":
                            logger.warning(
                                "Reranker backend %s unavailable (%s); falling back to torch",
                                self.backend,
                                type(exc).__name__,
                            )
                            torch_kwargs = {"device": self.device} if self.device else {}
                            self._model = load_model_local_first(
                                CrossEncoder, self.model_name, **torch_kwargs
                            )
                            self.backend = "torch"
                        else:
                            raise
                    if self.int8:
                        try:
                            import torch

                            inner = getattr(self._model, "model", None)
                            if inner is not None:
                                quantized = torch.ao.quantization.quantize_dynamic(
                                    inner, {torch.nn.Linear}, dtype=torch.qint8
                                )
                                self._model.model = quantized
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Reranker INT8 quantization unavailable (%s); using full precision",
                                type(exc).__name__,
                            )
                            self.int8 = False
                    self._load_ms = (time.perf_counter() - started) * 1000
                    self._ready = True
                    self._fast_path = None
                    self._fast_checked = False
                    self._fast_disabled = False
                    with self._stats_lock:
                        self._stats["load_ms"] = float(self._load_ms)
                    logger.info("Loaded reranker: %s", self.model_name)
        return self._model

    @model.setter
    def model(self, value) -> None:
        self._model = value
        self._ready = value is not None
        self._fast_path = None
        self._fast_checked = False
        self._fast_disabled = False

    def preload(self) -> bool:
        """Eagerly load and warm the model for readiness probes/predictable latency."""
        with self._load_lock:
            already_loaded = self._model is not None
            if already_loaded:
                self._ready = True
        model = self.model
        if not already_loaded:
            # Warm kernel/allocator paths so the first real query is not paying
            # one-time device compilation cost (especially MPS/ONNXRuntime).
            try:
                warm_text = ("warmup document about retrieval and memory context " * 12)[:512]
                warm_pairs = [["warmup query about memory retrieval", warm_text]] * max(
                    2, min(self.batch_size, 16)
                )
                for _ in range(2):
                    model.predict(
                        warm_pairs,
                        show_progress_bar=False,
                        batch_size=min(self.batch_size, 16),
                        convert_to_numpy=True,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Reranker warmup skipped: %s", exc)
        return self.is_ready

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            snapshot = dict(self._stats)
        snapshot["ready"] = self.is_ready
        snapshot["concurrency"] = self.concurrency
        snapshot["batch_size"] = self.batch_size
        snapshot["queue_timeout_ms"] = self.queue_timeout_ms
        snapshot["max_pair_tokens"] = self.max_pair_tokens
        snapshot["max_query_chars"] = self.max_query_chars
        snapshot["fast_max_length"] = self.fast_max_length
        snapshot["backend"] = self.backend
        snapshot["int8"] = self.int8
        model = self._model
        device = getattr(model, "device", None)
        snapshot["device"] = str(device) if device is not None else None
        return snapshot

    def reset_stats(self) -> None:
        with self._stats_lock:
            for key in ("calls", "candidate_pairs", "predict_pairs", "cache_hits", "timeouts"):
                self._stats[key] = 0
            for key in ("predict_ms",):
                self._stats[key] = 0.0

    def close(self) -> None:
        """Release model references and worker capacity (best-effort)."""
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        self._model = None
        self._ready = False

    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        return text[:max_chars]

    @staticmethod
    def _truncate_for_query(query: str, text: str, max_chars: int) -> str:
        """Select the query-relevant window from long memory text.

        Leading-truncation loses answer evidence stored late in a long session.
        Pick the overlapping window with the highest query-term coverage while
        preserving a deterministic leading window when no term matches.
        """
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        query_terms = {
            token
            for token in re.findall(r"[a-z0-9_]+", (query or "").casefold())
            if len(token) >= 3
        }
        if not query_terms:
            return text[:max_chars]
        # Split on turns/lines first so the window follows conversational units
        # instead of cutting mid-turn where possible.
        units = [line for line in text.splitlines() if line.strip()] or [text]
        best_window = text[:max_chars]
        best_score = -1.0
        current = ""
        for unit in units:
            candidate = f"{current}\n{unit}".strip() if current else unit
            if len(candidate) > max_chars and current:
                score = len(query_terms & set(re.findall(r"[a-z0-9_]+", current.casefold())))
                if score > best_score:
                    best_score = score
                    best_window = current[:max_chars]
                current = unit
                candidate = unit
            if len(candidate) > max_chars:
                # Hard-split an overlong single turn and score each slice.
                for start in range(0, len(candidate), max(1, max_chars // 2)):
                    piece = candidate[start : start + max_chars]
                    if len(piece) < max(64, max_chars // 4) and best_score >= 0:
                        break
                    score = len(query_terms & set(re.findall(r"[a-z0-9_]+", piece.casefold())))
                    if score > best_score:
                        best_score = score
                        best_window = piece
                current = ""
            else:
                current = candidate
        if current:
            score = len(query_terms & set(re.findall(r"[a-z0-9_]+", current.casefold())))
            if score > best_score:
                best_window = current[:max_chars]
        return best_window

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.concurrency,
                    thread_name_prefix="hippocampai-rerank",
                )
            return self._executor

    def _discover_fast_path(self) -> Optional[dict[str, Any]]:
        """Detect a stock CrossEncoder single-label layout for direct inference."""
        model = self._model
        if not isinstance(model, CrossEncoder):
            return None
        if type(model).__module__.startswith(("unittest.", "tests.")):
            return None
        try:
            children = list(model.named_children())
            if len(children) != 1:
                return None
            transformer = children[0][1]
            inner = getattr(transformer, "model", None)
            tokenizer = getattr(model, "tokenizer", None)
            if inner is None or not callable(tokenizer):
                return None
            if type(inner).__name__ in {"MagicMock", "Mock"}:
                return None
            if int(getattr(model, "num_labels", 1) or 1) != 1:
                return None
            if getattr(model, "module_kwargs", None):
                return None
            if getattr(model, "compiled_call_impl", None) is not None or getattr(
                model, "_compiled_call_impl", None
            ) is not None:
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
            max_length = int(
                getattr(tokenizer, "model_max_length", 0)
                or getattr(transformer, "max_seq_length", 0)
                or 512
            )
            if max_length <= 0 or max_length > 1_000_000:
                max_length = 512
            return {
                "torch": torch,
                "tokenizer": tokenizer,
                "inner": inner,
                "device": device,
                "forward_params": forward_params,
                "max_length": max_length,
                "activation_fn": getattr(model, "activation_fn", None),
            }
        except Exception:
            return None

    def _predict_fast(
        self,
        pairs: list[list[str]],
        path: dict[str, Any],
        max_length: Optional[int] = None,
    ) -> list[float]:
        torch = path["torch"]
        effective_max_length = int(path["max_length"])
        if max_length is not None and int(max_length) > 0:
            effective_max_length = min(effective_max_length, int(max_length))
        features = path["tokenizer"](
            pairs,
            padding=True,
            truncation=True,
            max_length=effective_max_length,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(path["device"])
            for key, value in features.items()
            if key in path["forward_params"]
        }
        with torch.inference_mode():
            output = path["inner"](**inputs, return_dict=True)
            scores = getattr(output, "logits", None)
            if scores is None:
                scores = output[0]
            activation_fn = path["activation_fn"]
            if activation_fn is not None:
                scores = activation_fn(scores)
            if scores.ndim > 1:
                scores = scores.squeeze(-1)
            return [float(value) for value in scores.detach().cpu().float().tolist()]

    def _predict_in_worker(
        self,
        pairs: list[list[str]],
        max_length: Optional[int] = None,
    ) -> list[float]:
        model = self.model
        predict_started = time.perf_counter()
        if not self._fast_disabled:
            if not self._fast_checked:
                self._fast_path = self._discover_fast_path()
                self._fast_checked = True
            if self._fast_path is not None:
                try:
                    scores = self._predict_fast(pairs, self._fast_path, max_length)
                    elapsed_ms = (time.perf_counter() - predict_started) * 1000
                    with self._stats_lock:
                        self._stats["predict_ms"] += elapsed_ms
                    return scores
                except Exception as exc:  # noqa: BLE001 - fall back safely
                    logger.debug("Fast reranker path unavailable: %s", exc)
                    self._fast_disabled = True
        kwargs: dict[str, object] = {"show_progress_bar": False}
        try:
            signature = inspect.signature(model.predict)
            if "batch_size" in signature.parameters:
                kwargs["batch_size"] = self.batch_size
            if "convert_to_numpy" in signature.parameters:
                kwargs["convert_to_numpy"] = True
        except (TypeError, ValueError):
            pass
        scores = model.predict(pairs, **kwargs)
        elapsed_ms = (time.perf_counter() - predict_started) * 1000
        with self._stats_lock:
            self._stats["predict_ms"] += elapsed_ms
        return [float(score) for score in scores]

    def _predict(
        self,
        pairs: list[list[str]],
        *,
        deadline: Optional[float] = None,
        queue_timeout_ms: Optional[float] = None,
        max_length: Optional[int] = None,
    ) -> list[float]:
        """Run prediction in a bounded worker with real request deadlines.

        Model loading and synchronous inference occur inside a bounded worker
        pool; the caller waits only until the configured deadline/queue budget
        expires. Timed-out workers keep their concurrency slot until they
        finish, preventing abandoned inference from exhausting resources.
        """
        timeout_ms = self.queue_timeout_ms if queue_timeout_ms is None else float(queue_timeout_ms)
        wait_seconds: Optional[float] = None
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                with self._stats_lock:
                    self._stats["timeouts"] += 1
                raise RerankTimeoutError("rerank prediction deadline already exceeded")
            wait_seconds = min(remaining, timeout_ms / 1000.0)
        elif timeout_ms > 0:
            wait_seconds = timeout_ms / 1000.0

        acquired = False
        if wait_seconds is not None:
            acquired = self._semaphore.acquire(timeout=max(0.0, wait_seconds))
            if not acquired:
                with self._stats_lock:
                    self._stats["timeouts"] += 1
                raise RerankTimeoutError("rerank concurrency queue wait timed out")
        else:
            self._semaphore.acquire()
            acquired = True

        try:
            if deadline is not None and time.perf_counter() >= deadline:
                with self._stats_lock:
                    self._stats["timeouts"] += 1
                raise RerankTimeoutError("rerank deadline exceeded before model call")

            with self._stats_lock:
                self._stats["predict_pairs"] += len(pairs)
                self._stats["max_observed_pairs"] = max(
                    int(self._stats["max_observed_pairs"]), len(pairs)
                )

            release_once = threading.Event()

            def _release_slot(_future: Future[Any]) -> None:
                if not release_once.is_set():
                    release_once.set()
                    with self._stats_lock:
                        self._stats["inflight"] = max(
                            0, int(self._stats["inflight"]) - 1
                        )
                    self._semaphore.release()

            executor = self._get_executor()
            with self._stats_lock:
                self._stats["inflight"] = int(self._stats["inflight"]) + 1
            try:
                future = executor.submit(
                    self._predict_in_worker,
                    pairs,
                    max_length,
                )
            except Exception:
                with self._stats_lock:
                    self._stats["inflight"] = max(0, int(self._stats["inflight"]) - 1)
                raise
            future.add_done_callback(_release_slot)
            acquired = False  # slot ownership now belongs to the future callback

            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    with self._stats_lock:
                        self._stats["timeouts"] += 1
                    if not future.cancel():
                        with self._stats_lock:
                            self._stats["abandoned"] += 1
                    raise RerankTimeoutError("rerank deadline exceeded before inference")
                try:
                    return future.result(timeout=remaining)
                except TimeoutError as exc:
                    # Do not interrupt Python CPU inference (unsafe); bound it
                    # with the worker slot and return fallback immediately.
                    with self._stats_lock:
                        self._stats["timeouts"] += 1
                    cancelled = future.cancel()
                    if not cancelled:
                        with self._stats_lock:
                            self._stats["abandoned"] += 1
                    raise RerankTimeoutError("rerank inference exceeded deadline") from exc

            return future.result()
        finally:
            if acquired:
                with self._stats_lock:
                    self._stats["inflight"] = max(0, int(self._stats["inflight"]) - 1)
                self._semaphore.release()

    def _rerank_impl(
        self,
        query: str,
        candidates: list[tuple[str, str, float]],
        top_k: int,
        *,
        deadline: Optional[float] = None,
        max_pairs: Optional[int] = None,
        max_pair_tokens: Optional[int] = None,
        queue_timeout_ms: Optional[float] = None,
    ) -> list[tuple[str, str, float, float]]:
        if not candidates:
            return []
        bounded_candidates = candidates
        if max_pairs is not None and max_pairs > 0 and len(bounded_candidates) > max_pairs:
            bounded_candidates = bounded_candidates[:max_pairs]
        pair_tokens = (
            self.max_pair_tokens if max_pair_tokens is None else max(16, int(max_pair_tokens))
        )
        max_chars = max(64, pair_tokens * 4)
        query_for_rerank = query
        if self.max_query_chars > 0 and len(query_for_rerank) > self.max_query_chars:
            query_for_rerank = query_for_rerank[: self.max_query_chars]
        visible_texts = [
            self._truncate_for_query(query, text, max_chars)
            for _, text, _ in bounded_candidates
        ]
        with self._stats_lock:
            self._stats["calls"] += 1
            self._stats["candidate_pairs"] += len(bounded_candidates)

        # Scope cache by model, truncation budget and document contents, not only
        # ID. Text edits must invalidate the previous score and models must not
        # share scores.
        query_hash = hashlib.sha256(
            (
                self.model_name
                + "\0"
                + str(max_chars)
                + "\0"
                + str(self.max_query_chars)
                + "\0"
                + query_for_rerank
            ).encode()
        ).hexdigest()
        cache_keys = [
            f"rerank:{query_hash}:{hashlib.sha256(text.encode()).hexdigest()}"
            for text in visible_texts
        ]
        cached_scores: dict[int, float] = {}
        uncached_pairs: list[list[str]] = []
        uncached_indices: list[int] = []
        for idx, text in enumerate(visible_texts):
            cached = self.cache.get(cache_keys[idx])
            if cached is not None:
                cached_scores[idx] = float(cached)
            else:
                uncached_pairs.append([query_for_rerank, text])
                uncached_indices.append(idx)
        if cached_scores:
            with self._stats_lock:
                self._stats["cache_hits"] += len(cached_scores)

        if uncached_pairs:
            scores = self._predict(
                uncached_pairs,
                deadline=deadline,
                queue_timeout_ms=queue_timeout_ms,
                max_length=self.fast_max_length,
            )
            if len(scores) != len(uncached_indices):
                raise RuntimeError("Reranker returned unexpected number of scores")
            for index, score in zip(uncached_indices, scores):
                self.cache.set(cache_keys[index], float(score))
                cached_scores[index] = float(score)

        results = [
            (doc_id, text, orig_score, cached_scores[idx])
            for idx, (doc_id, text, orig_score) in enumerate(bounded_candidates)
        ]
        results.sort(key=lambda item: item[3], reverse=True)
        return results[:top_k]

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str, float]],
        top_k: int = 20,
        *,
        deadline: Optional[float] = None,
        max_pairs: Optional[int] = None,
        max_pair_tokens: Optional[int] = None,
        queue_timeout_ms: Optional[float] = None,
    ) -> list[tuple[str, str, float, float]]:
        """Rerank candidates with caching, bounded pairs and optional deadline."""
        return self._rerank_impl(
            query,
            candidates,
            top_k,
            deadline=deadline,
            max_pairs=max_pairs,
            max_pair_tokens=max_pair_tokens,
            queue_timeout_ms=queue_timeout_ms,
        )

    def rerank_with_budget(
        self,
        query: str,
        candidates: list[tuple[str, str, float]],
        top_k: int = 20,
        *,
        deadline: Optional[float] = None,
        max_pairs: Optional[int] = None,
        max_pair_tokens: Optional[int] = None,
        queue_timeout_ms: Optional[float] = None,
    ) -> list[tuple[str, str, float, float]]:
        """Explicit budgeted entrypoint used by adaptive retrieval profiles."""
        return self._rerank_impl(
            query,
            candidates,
            top_k,
            deadline=deadline,
            max_pairs=max_pairs,
            max_pair_tokens=max_pair_tokens,
            queue_timeout_ms=queue_timeout_ms,
        )

    def rerank_single(self, text1: str, text2: str) -> float:
        """Compute similarity score between two texts using CrossEncoder."""
        cache_key = (
            "rerank-single:"
            + hashlib.sha256(repr((self.model_name, text1, text2)).encode()).hexdigest()
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return float(cached)
        score = float(
            self._predict([[text1, text2]], max_length=self.fast_max_length)[0]
        )
        self.cache.set(cache_key, score)
        return score
