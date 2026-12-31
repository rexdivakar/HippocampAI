"""The Redis rate limiter should count a rolling window and never block steady traffic."""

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

    def _get(self, key):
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

    def get(self, key):
        self.ops.append(("_get", (key,), {}))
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


def _to_bucket_second(clock, second):
    """Move the clock to the given second inside the current minute bucket."""
    clock.now = (int(clock.now) // 60) * 60 + second


def test_full_allowance_before_a_boundary_still_counts_after_it(monkeypatch):
    # 1 request at the start of a minute, 9 at its end, then 10 more right
    # after: that is 19 in a couple of seconds. A counter that just resets
    # when its window ends lets them all through.
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        _to_bucket_second(clock, 0)
        assert (await limiter.check_rate_limit(key_id, tier="free"))[0]
        clock.now += 59
        for _ in range(9):
            allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
            assert allowed
        clock.now += 2  # 1 second into the next minute
        second_burst = [(await limiter.check_rate_limit(key_id, tier="free"))[0] for _ in range(10)]
        assert second_burst.count(True) == 0
        allowed, info = await limiter.check_rate_limit(key_id, tier="free")
        assert not allowed
        assert info.window == "minute"
        # Once the reset time comes, one more request fits again.
        clock.now = info.reset_at
        allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed

    asyncio.run(run())


def test_usage_counts_the_rolling_window(monkeypatch):
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        _to_bucket_second(clock, 0)
        for _ in range(6):
            await limiter.check_rate_limit(key_id, tier="free")
        clock.now += 90  # halfway through the next minute
        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 3  # half of the previous minute's 6
        assert usage["minute"]["reset_at"] == int(clock.now) + 30
        assert usage["hour"]["count"] == 6
        clock.now += 60  # the 6 requests are now more than a minute old
        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 0

    asyncio.run(run())


def test_old_counter_keys_do_not_block_after_upgrade(monkeypatch):
    # During a rolling deploy, replicas on the old code keep refreshing the
    # old single-counter keys. Those must not block clients on the new code.
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()
    for window, seconds in limiter.WINDOW_SECONDS.items():
        limiter.redis.data[f"rate_limit:{key_id}:{window}"] = (10**9, clock.now + seconds)

    async def run():
        allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed

    asyncio.run(run())


def test_reset_limits_clears_the_counts(monkeypatch):
    clock, limiter = _setup(monkeypatch)
    key_id = uuid4()

    async def run():
        for _ in range(10):
            await limiter.check_rate_limit(key_id, tier="free")
        await limiter.reset_limits(key_id)
        usage = await limiter.get_current_usage(key_id, tier="free")
        assert usage["minute"]["count"] == 0
        allowed, _ = await limiter.check_rate_limit(key_id, tier="free")
        assert allowed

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
