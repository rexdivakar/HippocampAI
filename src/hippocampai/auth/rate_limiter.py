"""Redis-based rate limiter using sliding-window counters."""

import hashlib
import logging
import math
import time
from typing import Any
from uuid import UUID

from hippocampai.auth.models import RateLimitInfo

logger = logging.getLogger(__name__)


class LoginAttemptLimiter:
    """Throttle repeated failed login/session-validation attempts.

    Uses Redis when a shared client is available (distributed deployments),
    otherwise a bounded in-process failure counter for standalone nodes.
    """

    LOCAL_MAX_KEYS = 10000

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        window_seconds: int = 300,
        redis: Any = None,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.window_seconds = max(1, int(window_seconds))
        self.redis = redis
        self._attempts: dict[str, tuple[int, float]] = {}

    @staticmethod
    def make_key(*, ip_address: str | None = None, identifier: str | None = None) -> str:
        raw = f"{ip_address or 'unknown'}:{(identifier or '').strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _redis_key(key: str) -> str:
        return f"login_attempt:{key}"

    def _prune_local(self, now: float) -> None:
        if len(self._attempts) <= self.LOCAL_MAX_KEYS:
            return
        expired = [name for name, (_, expiry) in self._attempts.items() if expiry <= now]
        for name in expired:
            self._attempts.pop(name, None)

    async def check(self, key: str) -> tuple[bool, int]:
        """Return (blocked, retry_after_seconds)."""
        if self.redis is not None:
            redis_key = self._redis_key(key)
            try:
                raw = await self.redis.get(redis_key)
                count = int(raw or 0)
                if count >= self.max_attempts:
                    ttl = await self.redis.ttl(redis_key)
                    retry_after = int(ttl) if ttl and ttl > 0 else self.window_seconds
                    return True, max(1, retry_after)
                return False, 0
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Login attempt limiter Redis error (%s); falling back to local counters",
                    type(exc).__name__,
                )
        now = time.time()
        current = self._attempts.get(key)
        if current is None:
            return False, 0
        count, expires_at = current
        if expires_at <= now:
            self._attempts.pop(key, None)
            return False, 0
        if count >= self.max_attempts:
            return True, max(1, math.ceil(expires_at - now))
        return False, 0

    async def record_failure(self, key: str) -> None:
        if self.redis is not None:
            redis_key = self._redis_key(key)
            try:
                count = await self.redis.incr(redis_key)
                if int(count) == 1:
                    await self.redis.expire(redis_key, self.window_seconds)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Login attempt limiter Redis error (%s); falling back to local counters",
                    type(exc).__name__,
                )
        now = time.time()
        self._prune_local(now)
        current = self._attempts.get(key)
        if current is None or current[1] <= now:
            self._attempts[key] = (1, now + self.window_seconds)
        else:
            self._attempts[key] = (current[0] + 1, current[1])

    async def reset(self, key: str) -> None:
        if self.redis is not None:
            try:
                await self.redis.delete(self._redis_key(key))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Login attempt limiter Redis error on reset (%s)", type(exc).__name__
                )
        self._attempts.pop(key, None)


def get_login_limiter(request: Any) -> LoginAttemptLimiter:
    """Return the request app's login limiter, creating a local fallback if needed."""
    app_state = getattr(getattr(request, "app", None), "state", None)
    limiter = getattr(app_state, "login_limiter", None) if app_state is not None else None
    if limiter is None:
        limiter = LoginAttemptLimiter()
        if app_state is not None:
            try:
                app_state.login_limiter = limiter
            except Exception:  # noqa: BLE001
                pass
    return limiter


class RateLimiter:
    """Rate limiter using Redis sliding-window counters."""

    # Rate limits per tier (requests per time window)
    TIER_LIMITS = {
        "free": {
            "minute": 10,
            "hour": 100,
            "day": 1000,
        },
        "pro": {
            "minute": 100,
            "hour": 10000,
            "day": 100000,
        },
        "enterprise": {
            "minute": 1000,
            "hour": 100000,
            "day": 1000000,
        },
        "admin": {
            "minute": 10000,
            "hour": 1000000,
            "day": 10000000,
        },
    }

    # Window durations in seconds
    WINDOW_SECONDS = {
        "minute": 60,
        "hour": 3600,
        "day": 86400,
    }

    def __init__(self, redis: Any):
        """Initialize with Redis connection.

        Args:
            redis: Redis async client (or a compatible async cache client)
        """
        self.redis = redis

    # Bucketed keys are versioned so they never share a name with the old
    # single-counter keys (rate_limit:{id}:{window}). Replicas still running the
    # old code keep refreshing those keys during a rolling deploy; with separate
    # names they can't keep a client blocked on the new code. The old keys just
    # expire on their own.
    KEY_VERSION = "v2"

    def _bucket_key(self, api_key_id: UUID, window: str, bucket: int) -> str:
        return f"rate_limit:{self.KEY_VERSION}:{api_key_id}:{window}:{bucket}"

    def _window_state(
        self, api_key_id: UUID, window: str, now: float
    ) -> tuple[str, str, int, float]:
        """Return (current_key, previous_key, window_seconds, elapsed) for a window."""
        window_seconds = self.WINDOW_SECONDS[window]
        bucket = int(now // window_seconds)
        elapsed = now - bucket * window_seconds
        return (
            self._bucket_key(api_key_id, window, bucket),
            self._bucket_key(api_key_id, window, bucket - 1),
            window_seconds,
            elapsed,
        )

    @staticmethod
    def _estimate(previous: int, current: int, elapsed: float, window_seconds: int) -> float:
        """Requests in the rolling window ending now.

        The previous bucket is weighted by how much of it still overlaps the
        rolling window, assuming its requests were spread evenly.
        """
        weight = max(0.0, 1.0 - elapsed / window_seconds)
        return previous * weight + current

    @staticmethod
    def _retry_after(
        previous: int, current: int, limit: int, elapsed: float, window_seconds: int
    ) -> int:
        """Seconds until one more request fits, given the counts without it."""
        if current + 1 <= limit:
            if previous <= 0:
                return 1
            # Wait until the previous bucket's share has decayed enough.
            target = window_seconds * (1 - (limit - current - 1) / previous)
            return max(1, math.ceil(target - elapsed))
        # The current bucket alone is full: it has to roll over and decay first.
        target = window_seconds * (1 - (limit - 1) / current)
        return max(1, math.ceil(window_seconds - elapsed + target))

    async def check_rate_limit(
        self, api_key_id: UUID, tier: str = "free"
    ) -> tuple[bool, RateLimitInfo]:
        """Check if request is allowed under rate limits.

        Uses a sliding-window counter per time window (minute, hour, day): each
        window keeps a counter per fixed bucket, and the count for the rolling
        window is the current bucket plus the overlapping share of the previous
        one. A full allowance just before a bucket boundary therefore still
        counts right after it. All windows must be under their limits.

        Args:
            api_key_id: API key ID
            tier: User tier (free, pro, enterprise, admin)

        Returns:
            Tuple of (allowed, rate_limit_info)
            - allowed: True if request is allowed
            - rate_limit_info: RateLimitInfo with current limits
        """
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        now = time.time()
        windows = [
            (window, limit, *self._window_state(api_key_id, window, now))
            for window, limit in limits.items()
        ]

        # Count the request first and check the counts INCR returns, so parallel
        # requests can't all pass a read made before any of them counted.
        # Bucket keys live for two windows so the previous bucket can still be
        # read. The expiry is only set when a bucket starts (SET NX).
        pipe = self.redis.pipeline()
        for _window, _limit, current_key, previous_key, window_seconds, _elapsed in windows:
            pipe.set(current_key, 0, ex=2 * window_seconds, nx=True)
            pipe.incr(current_key)
            pipe.get(previous_key)
        results = await pipe.execute()

        counts: list[tuple[int, int]] = []
        for i in range(len(windows)):
            current = int(results[3 * i + 1])
            previous = int(results[3 * i + 2] or 0)
            counts.append((previous, current))

        for (window, limit, _ck, _pk, window_seconds, elapsed), (previous, current) in zip(
            windows, counts
        ):
            if self._estimate(previous, current, elapsed, window_seconds) <= limit:
                continue
            # Over the limit: take this request back out of every window so a
            # rejected call doesn't use up quota. SET NX first keeps a TTL on
            # the key even if it expired in between.
            undo = self.redis.pipeline()
            for _w, _l, undo_key, _p, undo_seconds, _e in windows:
                undo.set(undo_key, 0, ex=2 * undo_seconds, nx=True)
                undo.decr(undo_key)
            await undo.execute()

            retry_after = self._retry_after(previous, current - 1, limit, elapsed, window_seconds)
            return False, RateLimitInfo(
                limit=limit,
                remaining=0,
                reset_at=int(now) + retry_after,
                window=window,
            )

        # Return info for most restrictive window (minute)
        minute_index = next(i for i, item in enumerate(windows) if item[0] == "minute")
        _w, minute_limit, _ck, _pk, minute_seconds, minute_elapsed = windows[minute_index]
        previous, current = counts[minute_index]
        used = math.ceil(self._estimate(previous, current, minute_elapsed, minute_seconds))

        return True, RateLimitInfo(
            limit=minute_limit,
            remaining=max(0, minute_limit - used),
            reset_at=int(now - minute_elapsed + minute_seconds),
            window="minute",
        )

    async def get_current_usage(self, api_key_id: UUID, tier: str = "free") -> dict[str, dict]:
        """Get current usage across all windows.

        Args:
            api_key_id: API key ID
            tier: User tier

        Returns:
            Dict mapping window -> {count, limit, remaining, reset_at}. count is
            the rolling-window estimate, rounded up; reset_at is when the
            current bucket ends.
        """
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        now = time.time()
        usage = {}

        for window, limit in limits.items():
            current_key, previous_key, window_seconds, elapsed = self._window_state(
                api_key_id, window, now
            )
            current = int(await self.redis.get(current_key) or 0)
            previous = int(await self.redis.get(previous_key) or 0)
            count = math.ceil(self._estimate(previous, current, elapsed, window_seconds))

            usage[window] = {
                "count": count,
                "limit": limit,
                "remaining": max(0, limit - count),
                "reset_at": int(now - elapsed + window_seconds),
            }

        return usage

    async def reset_limits(self, api_key_id: UUID) -> None:
        """Reset all rate limit counters for an API key.

        Useful for testing or emergency rate limit resets.

        Args:
            api_key_id: API key ID
        """
        now = time.time()
        for window in self.WINDOW_SECONDS.keys():
            current_key, previous_key, _seconds, _elapsed = self._window_state(
                api_key_id, window, now
            )
            await self.redis.delete(current_key)
            await self.redis.delete(previous_key)
            # Counter left by the older single-key scheme, if any.
            await self.redis.delete(f"rate_limit:{api_key_id}:{window}")

    async def set_custom_limit(
        self, api_key_id: UUID, window: str, limit: int, duration_seconds: int
    ) -> None:
        """Set a custom rate limit for a specific key.

        Args:
            api_key_id: API key ID
            window: Window name (e.g., 'custom_5min')
            limit: Request limit
            duration_seconds: Window duration in seconds
        """
        key = f"rate_limit:{api_key_id}:{window}"
        await self.redis.set(key, 0, ex=duration_seconds)

    def get_tier_limits(self, tier: str = "free") -> dict[str, int]:
        """Get rate limits for a tier.

        Args:
            tier: User tier

        Returns:
            Dict mapping window -> limit
        """
        return self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])


class LocalRateLimiter(RateLimiter):
    """Process-local rate limiter used when Redis is not configured.

    Fixed-window counters live in memory for the lifetime of the process.
    For multi-worker/distributed deployments use the Redis-backed RateLimiter.
    """

    def __init__(self) -> None:
        self._counters: dict[str, tuple[int, float]] = {}

    def _get_counter(self, key: str, window_seconds: int) -> tuple[int, float]:
        now = time.time()
        current = self._counters.get(key)
        if current is None or current[1] <= now:
            expires_at = now + window_seconds
            self._counters[key] = (0, expires_at)
            return 0, expires_at
        return current

    async def check_rate_limit(  # type: ignore[override]
        self, api_key_id: UUID, tier: str = "free"
    ) -> tuple[bool, RateLimitInfo]:
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        now = time.time()

        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            count, expires_at = self._get_counter(key, self.WINDOW_SECONDS[window])
            if count >= limit:
                return False, RateLimitInfo(
                    limit=limit,
                    remaining=0,
                    reset_at=int(expires_at),
                    window=window,
                )

        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            count, expires_at = self._get_counter(key, self.WINDOW_SECONDS[window])
            self._counters[key] = (count + 1, expires_at)

        minute_key = f"rate_limit:{api_key_id}:minute"
        minute_count, minute_expiry = self._get_counter(minute_key, 60)
        minute_limit = limits["minute"]
        return True, RateLimitInfo(
            limit=minute_limit,
            remaining=max(0, minute_limit - minute_count),
            reset_at=int(minute_expiry if minute_expiry > now else now + 60),
            window="minute",
        )

    async def get_current_usage(  # type: ignore[override]
        self, api_key_id: UUID, tier: str = "free"
    ) -> dict[str, dict[str, Any]]:
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        now = time.time()
        usage: dict[str, dict[str, Any]] = {}
        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            current = self._counters.get(key)
            if current is None or current[1] <= now:
                current_count, expires_at = 0, now + self.WINDOW_SECONDS[window]
            else:
                current_count, expires_at = current
            usage[window] = {
                "count": current_count,
                "limit": limit,
                "remaining": max(0, limit - current_count),
                "reset_at": int(expires_at),
            }
        return usage

    async def reset_limits(self, api_key_id: UUID) -> None:  # type: ignore[override]
        prefix = f"rate_limit:{api_key_id}:"
        for key in [key for key in self._counters if key.startswith(prefix)]:
            self._counters.pop(key, None)

    async def set_custom_limit(  # type: ignore[override]
        self, api_key_id: UUID, window: str, limit: int, duration_seconds: int
    ) -> None:
        del limit  # API parity with the Redis limiter; only expiry/count is stored.
        key = f"rate_limit:{api_key_id}:{window}"
        self._counters[key] = (0, time.time() + duration_seconds)
