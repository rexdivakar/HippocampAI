"""Simple TTL cache."""

from threading import RLock
from typing import Any, Optional

from cachetools import TTLCache

_cache_instance = None
_cache_lock = RLock()


class Cache:
    def __init__(self, maxsize: int = 10000, ttl: int = 86400):
        self._lock = RLock()
        self.cache: TTLCache[str, Any] = TTLCache(maxsize=maxsize, ttl=ttl)

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            return self.cache.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.cache[key] = value

    def clear(self) -> None:
        with self._lock:
            self.cache.clear()


def get_cache(maxsize: int = 10000, ttl: int = 86400) -> Cache:
    global _cache_instance
    with _cache_lock:
        if _cache_instance is None:
            _cache_instance = Cache(maxsize=maxsize, ttl=ttl)
        return _cache_instance
