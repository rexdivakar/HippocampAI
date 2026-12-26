"""Provider resilience primitives: per-adapter circuit breakers."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class CircuitOpenError(RuntimeError):
    """Raised when a provider circuit is open and calls are being rejected."""

    def __init__(
        self,
        provider: str,
        model: str,
        retry_after: float,
        message: Optional[str] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.retry_after = max(0.0, float(retry_after))
        super().__init__(
            message
            or (f"Circuit breaker open for {provider}:{model}; retry after {self.retry_after:.1f}s")
        )


class CircuitBreaker:
    """Thread-safe closed -> open -> half-open circuit breaker.

    The breaker opens after ``failure_threshold`` consecutive failed logical
    invocations. While open, calls are rejected until ``recovery_timeout``
    passes; then a bounded number of half-open trial calls are admitted.
    A successful trial closes the circuit; a failed trial reopens it.
    """

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        enabled: bool = True,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.enabled = bool(enabled)
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = max(0.0, float(recovery_timeout))
        self.half_open_max_calls = max(1, int(half_open_max_calls))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self.state = "closed"
        self.failure_count = 0
        self.opened_at: Optional[float] = None
        self.half_open_in_flight = 0

    @classmethod
    def from_config(
        cls,
        provider: str,
        model: str,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> "CircuitBreaker":
        """Build a breaker from Config defaults/env overrides (never raises)."""
        try:
            from hippocampai.config import get_config

            config = get_config()
            return cls(
                provider=provider,
                model=model,
                enabled=bool(getattr(config, "llm_circuit_breaker_enabled", True)),
                failure_threshold=int(getattr(config, "llm_circuit_breaker_failure_threshold", 5)),
                recovery_timeout=float(
                    getattr(config, "llm_circuit_breaker_recovery_seconds", 30.0)
                ),
                half_open_max_calls=int(
                    getattr(config, "llm_circuit_breaker_half_open_max_calls", 1)
                ),
                clock=clock,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("CircuitBreaker config fallback (%s)", type(exc).__name__)
            return cls(provider=provider, model=model, clock=clock)

    def before_call(self) -> None:
        """Allow a call or raise ``CircuitOpenError`` with retry hint."""
        if not self.enabled:
            return
        with self._lock:
            if self.state == "closed":
                return
            now = self._clock()
            if self.state == "open":
                elapsed = now - (self.opened_at if self.opened_at is not None else now)
                remaining = self.recovery_timeout - elapsed
                if remaining > 0:
                    raise CircuitOpenError(self.provider, self.model, remaining)
                # Recovery window elapsed: transition to half-open trial.
                self.state = "half_open"
                self.half_open_in_flight = 0
            if self.half_open_in_flight >= self.half_open_max_calls:
                raise CircuitOpenError(
                    self.provider,
                    self.model,
                    max(1.0, self.recovery_timeout),
                    message=(
                        f"Circuit breaker half-open for {self.provider}:{self.model}; "
                        "trial call already in flight"
                    ),
                )
            self.half_open_in_flight += 1

    def record_success(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.state = "closed"
            self.failure_count = 0
            self.opened_at = None
            self.half_open_in_flight = 0

    def record_failure(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            self.failure_count += 1
            if self.state == "half_open" or self.failure_count >= self.failure_threshold:
                self.state = "open"
                self.opened_at = self._clock()
                self.half_open_in_flight = 0

    def reset(self) -> None:
        with self._lock:
            self.state = "closed"
            self.failure_count = 0
            self.opened_at = None
            self.half_open_in_flight = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "provider": self.provider,
                "model": self.model,
                "enabled": self.enabled,
                "state": self.state,
                "failure_count": self.failure_count,
                "opened_at": self.opened_at,
                "half_open_in_flight": self.half_open_in_flight,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout": self.recovery_timeout,
            }


def ensure_circuit_breaker(owner: Any, provider: str, model: str) -> CircuitBreaker:
    """Return an adapter's breaker, lazily creating one for __new__-built objects."""
    breaker = getattr(owner, "circuit_breaker", None)
    if isinstance(breaker, CircuitBreaker):
        return breaker
    breaker = CircuitBreaker.from_config(provider, model)
    try:
        owner.circuit_breaker = breaker
    except Exception:  # noqa: BLE001
        pass
    return breaker
