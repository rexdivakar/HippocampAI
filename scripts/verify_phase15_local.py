#!/usr/bin/env python3
"""Local Phase 15 verification: provider circuit breaker behavior."""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def main() -> int:
    time.sleep = lambda seconds: None  # no retry backoff in local check
    from hippocampai.adapters.provider_openai import OpenAILLM
    from hippocampai.adapters.resilience import CircuitBreaker, CircuitOpenError
    from hippocampai.telemetry import classify_llm_error

    clock = FakeClock()
    breaker = CircuitBreaker(
        provider="openai",
        model="test",
        failure_threshold=2,
        recovery_timeout=10,
        clock=clock,
    )
    breaker.before_call()
    breaker.record_failure()
    check(
        breaker.state == "closed" and breaker.failure_count == 1,
        "breaker stays closed below failure threshold",
    )
    breaker.record_failure()
    check(breaker.state == "open", "breaker opens at failure threshold")
    try:
        breaker.before_call()
        raise AssertionError("expected CircuitOpenError")
    except CircuitOpenError as exc:
        check(
            exc.provider == "openai" and exc.model == "test" and 0 < exc.retry_after <= 10,
            "open circuit rejects with retry_after hint",
        )
    clock.advance(11)
    breaker.before_call()
    check(
        breaker.state == "half_open" and breaker.half_open_in_flight == 1,
        "breaker admits bounded half-open trial after recovery window",
    )
    try:
        breaker.before_call()
        raise AssertionError("expected CircuitOpenError for concurrent trial")
    except CircuitOpenError:
        pass
    check(True, "half-open breaker rejects concurrent trial calls")
    breaker.record_success()
    check(
        breaker.state == "closed" and breaker.failure_count == 0,
        "successful trial closes breaker and resets failures",
    )

    class FakeClockBreaker(CircuitBreaker):
        pass

    adapter_breaker = FakeClockBreaker(
        provider="openai",
        model="test-model",
        failure_threshold=2,
        recovery_timeout=10,
        clock=FakeClock(),
    )
    llm = OpenAILLM.__new__(OpenAILLM)
    llm.model = "test-model"
    llm.client = MagicMock()
    llm.circuit_breaker = adapter_breaker
    llm.client.chat.completions.create.side_effect = ConnectionError("down")
    assert llm.chat([{"role": "user", "content": "hi"}]) == ""
    assert llm.chat([{"role": "user", "content": "hi"}]) == ""
    calls = llm.client.chat.completions.create.call_count
    check(
        adapter_breaker.state == "open" and calls == 6,
        "adapter records logical failures after retries and opens",
    )
    assert llm.chat([{"role": "user", "content": "hi"}]) == ""
    check(
        llm.client.chat.completions.create.call_count == calls,
        "open adapter circuit avoids upstream provider calls",
    )
    error_type, retry_reason = classify_llm_error(CircuitOpenError("openai", "test", 3.0))
    check(
        error_type == "circuit_open" and retry_reason == "circuit_open",
        "circuit-open errors classify for telemetry",
    )

    disabled = CircuitBreaker(provider="ollama", model="test", enabled=False, failure_threshold=1)
    for _ in range(3):
        disabled.before_call()
        disabled.record_failure()
    check(
        disabled.state == "closed" and disabled.failure_count == 0,
        "disabled circuit breaker is a no-op",
    )

    print("Phase 15 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
