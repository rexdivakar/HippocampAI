"""Process-local async cache compatible with the Redis memory KV store.

Used for standalone/single-process profiles when Redis is not configured or
unavailable (``CACHE_BACKEND=local`` or ``auto`` fallback). Qdrant remains the
authoritative memory store; cached entries are disposable and process-scoped.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Optional, Set

from hippocampai.storage.redis_store import (
    AsyncMemoryKVStore,
    _json_serializer,
)

logger = logging.getLogger(__name__)


class _LocalPipeline:
    """Minimal async command buffer matching the Redis pipeline calls we use."""

    def __init__(self, store: "LocalRedisKVStore") -> None:
        self._store = store
        self._ops: list[Any] = []

    def setex(self, key: str, ttl_seconds: int, serialized: str) -> "_LocalPipeline":
        self._ops.append(lambda: self._store._set_raw(key, serialized, ttl_seconds))
        return self

    def set(self, key: str, value: Any) -> "_LocalPipeline":
        self._ops.append(lambda: self._store._set_raw(key, value))
        return self

    def sadd(self, key: str, *values: str) -> "_LocalPipeline":
        self._ops.append(lambda: self._store._sadd(key, *values))
        return self

    def srem(self, key: str, *values: str) -> "_LocalPipeline":
        self._ops.append(lambda: self._store._srem(key, *values))
        return self

    def delete(self, key: str) -> "_LocalPipeline":
        self._ops.append(lambda: self._store._delete(key))
        return self

    async def execute(self) -> list[Any]:
        results = [op() for op in self._ops]
        self._ops.clear()
        return results


class LocalRedisKVStore:
    """In-process TTL key/value + set store with the AsyncRedisKVStore surface."""

    _client = None  # parity with AsyncRedisKVStore for health-check code paths

    def __init__(self, max_entries: int = 10000, max_bytes: int = 32 * 1024 * 1024) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._values: OrderedDict[str, Any] = OrderedDict()
        self._expires: dict[str, float] = {}
        self._sizes: dict[str, int] = {}
        self._total_bytes = 0

    @staticmethod
    def _value_size(value: Any) -> int:
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        if isinstance(value, set):
            return sum(len(str(item).encode("utf-8")) + 8 for item in value)
        try:
            return len(json.dumps(value, default=_json_serializer).encode("utf-8"))
        except Exception:
            return len(str(value).encode("utf-8"))

    def _remove_raw(self, key: str) -> bool:
        existed = key in self._values
        self._values.pop(key, None)
        self._expires.pop(key, None)
        removed_size = self._sizes.pop(key, 0)
        self._total_bytes = max(0, self._total_bytes - removed_size)
        return existed

    def _purge(self, key: str) -> None:
        expiry = self._expires.get(key)
        if expiry is not None and time.monotonic() >= expiry:
            self._remove_raw(key)

    def _purge_all(self) -> None:
        for key in list(self._expires):
            self._purge(key)

    def _evict_if_needed(self, protected_key: Optional[str] = None) -> None:
        while self._values and (
            len(self._values) > self.max_entries or self._total_bytes > self.max_bytes
        ):
            oldest = next(iter(self._values))
            if oldest == protected_key and len(self._values) == 1:
                if self._total_bytes > self.max_bytes:
                    self._remove_raw(oldest)
                break
            if oldest == protected_key:
                # Find the next oldest key to preserve the newly written key.
                candidates = [k for k in self._values if k != protected_key]
                if not candidates:
                    break
                oldest = candidates[0]
            self._remove_raw(oldest)

    def _set_raw(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        self._remove_raw(key)
        size = self._value_size(value)
        if size > self.max_bytes:
            logger.warning("Skipping local cache entry %s exceeding max_bytes", key)
            return
        self._values[key] = value
        self._sizes[key] = size
        self._total_bytes += size
        if ttl_seconds:
            self._expires[key] = time.monotonic() + ttl_seconds
        self._evict_if_needed(protected_key=key)

    def _get_raw(self, key: str) -> Optional[Any]:
        self._purge(key)
        value = self._values.get(key)
        if value is not None:
            self._values.move_to_end(key)
        return value

    def _delete(self, key: str) -> bool:
        self._purge(key)
        return self._remove_raw(key)

    def _sadd(self, key: str, *values: str) -> int:
        self._purge(key)
        current = self._values.get(key)
        if current is None:
            current = set()
            self._values[key] = current
            self._sizes[key] = 0
            self._values.move_to_end(key)
        if not isinstance(current, set):
            raise TypeError(f"Key {key!r} does not hold a set")
        before = len(current)
        current.update(str(value) for value in values)
        new_size = self._value_size(current)
        self._total_bytes += new_size - self._sizes.get(key, 0)
        self._sizes[key] = new_size
        self._evict_if_needed(protected_key=key)
        return len(current) - before

    def _srem(self, key: str, *values: str) -> int:
        self._purge(key)
        current = self._values.get(key)
        if not isinstance(current, set):
            return 0
        before = len(current)
        for value in values:
            current.discard(str(value))
        if not current:
            self._remove_raw(key)
        else:
            new_size = self._value_size(current)
            self._total_bytes += new_size - self._sizes.get(key, 0)
            self._sizes[key] = new_size
        return before - len(current)

    async def connect(self) -> None:
        """No-op: local cache has no connection."""
        return None

    async def close(self) -> None:
        """No-op: local cache lifetime is the process lifetime."""
        return None

    async def incr(self, key: str) -> int:
        """Atomically increment a numeric counter key and return its new value."""
        self._purge(key)
        raw = self._values.get(key)
        current = 0
        if raw is not None:
            try:
                current = int(json.loads(raw)) if isinstance(raw, str) else int(raw)
            except (TypeError, ValueError):
                current = 0
        updated = current + 1
        self._set_raw(key, updated, None)
        return updated

    async def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        serialized = json.dumps(value, default=_json_serializer)
        self._set_raw(key, serialized, ttl_seconds)

    async def get(self, key: str) -> Optional[Any]:
        value = self._get_raw(key)
        if value is None:
            return None
        if isinstance(value, set):
            return set(value)
        if isinstance(value, str):
            return json.loads(value)
        return value

    async def delete(self, key: str) -> bool:
        return self._delete(key)

    async def exists(self, key: str) -> bool:
        self._purge(key)
        return key in self._values

    async def keys(self, pattern: str = "*") -> list[str]:
        self._purge_all()
        return [key for key in sorted(self._values) if fnmatch.fnmatch(key, pattern)]

    async def clear(self) -> None:
        self._values.clear()
        self._expires.clear()
        self._sizes.clear()
        self._total_bytes = 0

    async def size(self) -> int:
        self._purge_all()
        return len(self._values)

    def stats(self) -> dict[str, int]:
        self._purge_all()
        return {
            "entries": len(self._values),
            "bytes": self._total_bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
        }

    async def sadd(self, key: str, *values: str) -> int:
        return self._sadd(key, *values)

    async def smembers(self, key: str) -> Set[str]:
        value = self._get_raw(key)
        if value is None:
            return set()
        if not isinstance(value, set):
            raise TypeError(f"Key {key!r} does not hold a set")
        return set(value)

    async def srem(self, key: str, *values: str) -> int:
        return self._srem(key, *values)

    async def pipeline(self) -> _LocalPipeline:
        return _LocalPipeline(self)


class LocalMemoryKVStore(AsyncMemoryKVStore):
    """AsyncMemoryKVStore-compatible process-local cache."""

    def __init__(
        self,
        redis_url: str = "",
        cache_ttl: int = 300,
        max_connections: int = 100,
        min_idle: int = 10,
        max_entries: int = 10000,
        max_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        del redis_url, max_connections, min_idle
        self.store = LocalRedisKVStore(max_entries=max_entries, max_bytes=max_bytes)
        self.cache_ttl = cache_ttl

    @property
    def raw_client(self) -> Optional[Any]:
        return None

    @property
    def backend_name(self) -> str:
        return "local"


async def create_memory_kv_store(
    redis_url: str,
    cache_ttl: int,
    max_connections: int = 100,
    min_idle: int = 10,
    backend: str = "auto",
    max_entries: int = 10000,
    max_bytes: int = 32 * 1024 * 1024,
) -> AsyncMemoryKVStore:
    """Create a cache store according to ``CACHE_BACKEND``.

    ``auto`` tries Redis first and falls back to the process-local cache.
    ``redis`` requires Redis. ``local`` never initializes Redis.
    """
    choice = (backend or "auto").strip().lower()
    if choice not in {"auto", "redis", "local"}:
        raise ValueError(f"Unsupported CACHE_BACKEND: {backend!r}. Use 'auto', 'redis' or 'local'.")

    if choice == "local":
        logger.info("Using process-local memory cache (no Redis)")
        return LocalMemoryKVStore(cache_ttl=cache_ttl, max_entries=max_entries, max_bytes=max_bytes)

    store = AsyncMemoryKVStore(
        redis_url=redis_url,
        cache_ttl=cache_ttl,
        max_connections=max_connections,
        min_idle=min_idle,
    )
    try:
        await store.connect()
        return store
    except Exception as exc:  # noqa: BLE001
        try:
            await store.close()
        except Exception:  # noqa: BLE001
            logger.debug("Ignoring cache close failure during fallback", exc_info=True)
        if choice == "redis":
            raise
        logger.warning(
            "Redis cache unavailable (%s); falling back to process-local cache",
            type(exc).__name__,
        )
        return LocalMemoryKVStore(cache_ttl=cache_ttl, max_entries=max_entries, max_bytes=max_bytes)
