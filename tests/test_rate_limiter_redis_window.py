"""The Redis rate limiter should reset each window on time, even under steady traffic."""

import asyncio
from uuid import uuid4

from hippocampai.auth import rate_limiter as rl
from hippocampai.auth.rate_limiter import RateLimiter


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now


class _FakeRedis:
    """Small async Redis stand-in with real TTL behaviour (INCR keeps the TTL)."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.data: dict[str, tuple[int, float | None]] = {}

    def _live(self, key: str):
        item = self.data.get(key)
        if item is None:
            return None
        value, expires_at = item
        if expires_at is not None and expires_at <= self.clock.now:
            self.data.pop(key, None)
            return None
        return item

    async def get(self, key):
        await asyncio.sleep(0)  # let other requests run, like a real round trip
        item = self._live(key)
        return None if item is None else str(item[0]).encode()

    async def ttl(self, key):
        item = self._live(key)
        if item is None:
            return -2
        if item[1] is None:
            return -1
        return int(item[1] - self.clock.now)

    async def delete(self, key):
        self.data.pop(key, None)

    def _incr(self, key):
        item = self._live(key)
        value, expires_at = item if item is not None else (0, None)
        self.data[key] = (value + 1, expires_at)
        return value + 1

    def _decr(self, key):
        item = self._live(key)
        value, expires_at = item if item is not None else (0, None)
        self.data[key] = (value - 1, expires_at)
        return value - 1

    def _expire(self, key, seconds, nx=False):
        item = self._live(key)
        if item is None:
            return False
        if nx and item[1] is not None:
            return False
        self.data[key] = (item[0], self.clock.now + seconds)
        return True

    def _set(self, key, value, ex=None, nx=False):
        if nx and self._live(key) is not None:
            return None
        self.data[key] = (int(value), None if ex is None else self.clock.now + ex)
        return True

    def pipeline(self, *args, **kwargs):
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis: _FakeRedis) -> None:
        self.redis = redis
        self.ops = []

    def incr(self, key):
        self.ops.append(("_incr", (key,), {}))
        return self

    def decr(self, key):
        self.ops.append(("_decr", (key,), {}))
        return self

    def expire(self, key, seconds, **kwargs):
        self.ops.append(("_expire", (key, seconds), kwargs))
        return self

    def set(self, key, value, **kwargs):
        self.ops.append(("_set", (key, value), kwargs))
        return self

    async def execute(self):
        await asyncio.sleep(0)
        results = [getattr(self.redis, name)(*args, **kw) for name, args, kw in self.ops]
        self.ops = []
        return results


def _setup(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(rl.time, "time", clock.time)
    return clock, RateLimiter(_FakeRedis(clock))


def test_steady_traffic_under_limit_is_never_blocked(monkeypatch):
    # Free tier allows 10 requests a minute. One request every 30 seconds is
    # 2 a minute, so it should never hit the limit.
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        for i in range(20):
            allowed, info = await limiter.check_rate_limit(key_id, tier="free")
            assert allowed, f"request {i} blocked in the {info.window} window"
            clock.now += 30

    asyncio.run(run())


def test_minute_window_resets_sixty_seconds_after_first_request(monkeypatch):
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        await limiter.check_rate_limit(key_id, tier="free")
        clock.now += 50
        await limiter.check_rate_limit(key_id, tier="free")
        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 2
        # The window started with the first request, so 10s are left.
        assert usage["minute"]["reset_at"] == int(clock.now) + 10
        clock.now += 15  # 65s after the first request
        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 0

    asyncio.run(run())


def test_burst_over_limit_is_still_blocked(monkeypatch):
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        for _ in range(10):
            allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
            assert allowed
        allowed, info = await limiter.check_rate_limit(key_id, tier="free")
        assert not allowed
        assert info.window == "minute"
        clock.now += 61
        allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed

    asyncio.run(run())


def test_parallel_requests_cannot_go_over_the_limit(monkeypatch):
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        results = await asyncio.gather(
            *(limiter.check_rate_limit(key_id, tier="free") for _ in range(15))
        )
        allowed = [ok for ok, _ in results if ok]
        assert len(allowed) == 10
        usage = await limiter.get_current_usage(key_id, tier="free")
        # Rejected calls are taken back out, so they don't use up the hour or day.
        assert usage["minute"]["count"] == 10
        assert usage["hour"]["count"] == 10
        assert usage["day"]["count"] == 10

    asyncio.run(run())
