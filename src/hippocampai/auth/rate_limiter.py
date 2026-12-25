"""Redis-based rate limiter using sliding window algorithm."""

import time
from typing import Any
from uuid import UUID

from hippocampai.auth.models import RateLimitInfo


class RateLimiter:
    """Rate limiter using Redis sliding window algorithm."""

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

        Uses sliding window algorithm with multiple time windows.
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

        # Check all windows
        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            window_seconds = self.WINDOW_SECONDS[window]

            # Get current count
            count = await self.redis.get(key)
            current_count = int(count) if count else 0

            # Check if over limit
            if current_count >= limit:
                # Calculate reset time
                ttl = await self.redis.ttl(key)
                reset_at = int(time.time()) + (ttl if ttl > 0 else window_seconds)

                return False, RateLimitInfo(
                    limit=limit,
                    remaining=0,
                    reset_at=reset_at,
                    window=window,
                )

        # All windows OK - increment counters atomically
        pipe = self.redis.pipeline()
        for window, limit in limits.items():
            key = f"rate_limit:{api_key_id}:{window}"
            window_seconds = self.WINDOW_SECONDS[window]

            pipe.incr(key)
            pipe.expire(key, window_seconds)

        await pipe.execute()

        # Return info for most restrictive window (minute)
        minute_key = f"rate_limit:{api_key_id}:minute"
        minute_count = await self.redis.get(minute_key)
        current_count = int(minute_count) if minute_count else 1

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

    Sliding-window counters live in memory for the lifetime of the process.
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
