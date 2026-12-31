"""Redis-based rate limiter using fixed-window counters."""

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
    """Rate limiter using Redis fixed-window counters."""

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

    async def check_rate_limit(
        self, api_key_id: UUID, tier: str = "free"
    ) -> tuple[bool, RateLimitInfo]:
        """Check if request is allowed under rate limits.

        Uses a fixed-window counter per time window (minute, hour, day). Each
        window starts at its first request and resets after its duration.
        All windows must be under their respective limits.

        Args:
            api_key_id: API key ID
            tier: User tier (free, pro, enterprise, admin)

        Returns:
            Tuple of (allowed, rate_limit_info)
            - allowed: True if request is allowed
            - rate_limit_info: RateLimitInfo with current limits
        """
        # Get limits for tier
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        windows = [
            (window, limit, f"rate_limit:{api_key_id}:{window}", self.WINDOW_SECONDS[window])
            for window, limit in limits.items()
        ]

        # Count the request first and check the counts INCR returns. Reading
        # the counters and incrementing them in separate steps let parallel
        # requests all pass the read before any of them counted.
        # The expiry is only set when a window starts (SET NX). Setting it on
        # every request would push the reset back each time, so steady traffic
        # below the limit would keep adding to one window and get blocked.
        pipe = self.redis.pipeline()
        for _window, _limit, key, window_seconds in windows:
            pipe.set(key, 0, ex=window_seconds, nx=True)
            pipe.incr(key)
        results = await pipe.execute()
        counts = [int(results[2 * i + 1]) for i in range(len(windows))]

        for (window, limit, key, window_seconds), count in zip(windows, counts):
            if count <= limit:
                continue
            # Over the limit: take this request back out of every window so a
            # rejected call doesn't use up quota. SET NX first keeps a TTL on
            # the key even if it expired in between.
            undo = self.redis.pipeline()
            for _w, _l, undo_key, undo_seconds in windows:
                undo.set(undo_key, 0, ex=undo_seconds, nx=True)
                undo.decr(undo_key)
            await undo.execute()

            ttl = await self.redis.ttl(key)
            reset_at = int(time.time()) + (ttl if ttl > 0 else window_seconds)
            return False, RateLimitInfo(
                limit=limit,
                remaining=0,
                reset_at=reset_at,
                window=window,
            )

        # Return info for most restrictive window (minute)
        minute_index = next(i for i, item in enumerate(windows) if item[0] == "minute")
        minute_key = windows[minute_index][2]
        current_count = counts[minute_index]

        minute_limit = limits["minute"]
        ttl = await self.redis.ttl(minute_key)
        reset_at = int(time.time()) + (ttl if ttl > 0 else 60)

        return True, RateLimitInfo(
            limit=minute_limit,
            remaining=max(0, minute_limit - current_count),
            reset_at=reset_at,
            window="minute",
        )

    async def get_current_usage(self, api_key_id: UUID, tier: str = "free") -> dict[str, dict]:
        """Get current usage across all windows.

        Args:
            api_key_id: API key ID
            tier: User tier

        Returns:
            Dict mapping window -> {count, limit, remaining, reset_at}
        """
        limits = self.TIER_LIMITS.get(tier, self.TIER_LIMITS["free"])
        usage = {}

        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            count = await self.redis.get(key)
            current_count = int(count) if count else 0

            ttl = await self.redis.ttl(key)
            window_seconds = self.WINDOW_SECONDS[window]
            reset_at = int(time.time()) + (ttl if ttl > 0 else window_seconds)

            usage[window] = {
                "count": current_count,
                "limit": limit,
                "remaining": max(0, limit - current_count),
                "reset_at": reset_at,
            }

        return usage

    async def reset_limits(self, api_key_id: UUID) -> None:
        """Reset all rate limit counters for an API key.

        Useful for testing or emergency rate limit resets.

        Args:
            api_key_id: API key ID
        """
        for window in self.WINDOW_SECONDS.keys():
            key = f"rate_limit:{api_key_id}:{window}"
            await self.redis.delete(key)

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
