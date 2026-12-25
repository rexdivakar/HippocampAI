"""Tests for local cache fallback and process-local rate limiting."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from hippocampai.auth.rate_limiter import LocalRateLimiter
from hippocampai.storage.local_store import (
    LocalMemoryKVStore,
    create_memory_kv_store,
)
from hippocampai.storage.redis_store import AsyncMemoryKVStore

pytestmark = pytest.mark.unit


class TestLocalMemoryKVStore:
    @pytest.mark.asyncio
    async def test_memory_indexes_batch_and_stats(self):
        store = LocalMemoryKVStore(cache_ttl=60)
        await store.connect()
        await store.set_memory("m1", {"user_id": "alice", "tags": ["work", "python"]})
        await store.set_memory("m2", {"user_id": "alice", "tags": ["home"]})
        await store.set_memory("m3", {"user_id": "bob", "tags": ["work"]})

        assert (await store.get_memory("m1"))["tags"] == ["work", "python"]
        assert sorted(await store.get_user_memories("alice")) == ["m1", "m2"]
        assert sorted(await store.get_memories_by_tag("work")) == ["m1", "m3"]

        await store.batch_set_memories(
            [
                ("m4", {"user_id": "alice", "tags": ["batch"]}),
                ("m5", {"user_id": "bob", "tags": ["batch"]}),
            ]
        )
        assert (await store.get_memory("m4"))["user_id"] == "alice"
        assert sorted(await store.get_memories_by_tag("batch")) == ["m4", "m5"]

        await store.batch_delete_memories(["m1"])
        assert await store.get_memory("m1") is None
        assert sorted(await store.get_user_memories("alice")) == ["m2", "m4"]

        await store.clear_user_cache("alice")
        assert await store.get_user_memories("alice") == []
        assert await store.get_memory("m2") is None

        stats = await store.get_stats()
        assert stats["total_keys"] > 0
        assert stats["user_indices"] == 1  # bob remains
        await store.close()

    @pytest.mark.asyncio
    async def test_ttl_store_set_get_delete_and_pipeline(self):
        store = LocalMemoryKVStore(cache_ttl=60)
        await store.store.set("query", ["a", "b"], ttl_seconds=60)
        assert await store.store.get("query") == ["a", "b"]
        assert await store.store.exists("query") is True

        await store.store.set("short", {"x": 1}, ttl_seconds=0.01)
        assert await store.store.get("short") == {"x": 1}
        await asyncio.sleep(0.03)
        assert await store.store.get("short") is None
        assert await store.store.exists("short") is False

        pipe = await store.backend.pipeline()
        pipe.setex("raw", 60, '{"v": 2}')
        pipe.sadd("set", "a", "b")
        pipe.srem("set", "a")
        await pipe.execute()
        assert await store.store.get("raw") == {"v": 2}
        assert await store.store.smembers("set") == {"b"}

        assert await store.store.delete("raw") is True
        assert await store.store.delete("raw") is False
        await store.store.delete("query")
        assert await store.store.keys("*") == ["set"]
        await store.store.clear()
        assert await store.store.size() == 0
        await store.close()

    @pytest.mark.asyncio
    async def test_factory_local_and_auto_fallback(self, monkeypatch):
        local = await create_memory_kv_store(
            redis_url="redis://127.0.0.1:1/0", cache_ttl=30, backend="local"
        )
        assert isinstance(local, LocalMemoryKVStore)
        assert local.backend_name == "local"
        assert local.raw_client is None

        async def unavailable(self):
            raise ConnectionError("redis down")

        monkeypatch.setattr(AsyncMemoryKVStore, "connect", unavailable)
        fallback = await create_memory_kv_store(
            redis_url="redis://127.0.0.1:1/0", cache_ttl=30, backend="auto"
        )
        assert isinstance(fallback, LocalMemoryKVStore)
        with pytest.raises(ConnectionError):
            await create_memory_kv_store(
                redis_url="redis://127.0.0.1:1/0", cache_ttl=30, backend="redis"
            )
        with pytest.raises(ValueError, match="Unsupported CACHE_BACKEND"):
            await create_memory_kv_store(
                redis_url="redis://127.0.0.1:1/0", cache_ttl=30, backend="invalid"
            )


class TestLocalRateLimiter:
    @pytest.mark.asyncio
    async def test_limits_usage_reset_and_custom_limit(self):
        limiter = LocalRateLimiter()
        key_id = uuid4()
        for i in range(10):
            allowed, info = await limiter.check_rate_limit(key_id, tier="free")
            assert allowed is True, f"request {i} unexpectedly denied"
            assert info.limit == 10
        allowed, info = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed is False
        assert info.remaining == 0
        assert info.window in {"minute", "hour", "day"}

        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 10
        assert usage["minute"]["remaining"] == 0

        await limiter.reset_limits(key_id)
        allowed, info = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed is True
        assert info.remaining == 9

        await limiter.set_custom_limit(key_id, "custom_5min", 5, 300)
        assert limiter._counters[f"rate_limit:{key_id}:custom_5min"][0] == 0
        assert limiter.get_tier_limits("unknown") == limiter.TIER_LIMITS["free"]
