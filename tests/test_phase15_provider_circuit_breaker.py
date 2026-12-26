"""Tests for Phase 15 per-adapter provider circuit breakers."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

import hippocampai.config as config_module
import hippocampai.telemetry as telemetry_module
from hippocampai.adapters.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    ensure_circuit_breaker,
)
from hippocampai.config import Config
from hippocampai.telemetry import classify_llm_error, get_telemetry

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    telemetry_module._global_telemetry = None
    yield
    telemetry_module._global_telemetry = None


def _success_response(content: str = "ok"):
    usage = MagicMock()
    usage.prompt_tokens = 2
    usage.completion_tokens = 1
    usage.total_tokens = 3
    usage.prompt_tokens_details = None
    usage.completion_tokens_details = None
    choice = MagicMock()
    choice.finish_reason = "stop"
    choice.message.content = content
    response = MagicMock()
    response.id = "req_1"
    response.model = "test-model"
    response.usage = usage
    response.choices = [choice]
    return response


class TestCircuitBreakerStateMachine:
    def test_opens_after_threshold_and_rejects_until_recovery(self):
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
        assert breaker.state == "closed" and breaker.failure_count == 1
        breaker.record_failure()
        assert breaker.state == "open"

        with pytest.raises(CircuitOpenError) as open_error:
            breaker.before_call()
        assert open_error.value.provider == "openai"
        assert open_error.value.model == "test"
        assert 0 < open_error.value.retry_after <= 10

        clock.advance(11)
        breaker.before_call()
        assert breaker.state == "half_open"
        assert breaker.half_open_in_flight == 1
        with pytest.raises(CircuitOpenError):
            breaker.before_call()  # only one half-open trial allowed
        breaker.record_success()
        assert breaker.state == "closed"
        assert breaker.failure_count == 0

    def test_half_open_failure_reopens_and_reset_closes(self):
        clock = FakeClock()
        breaker = CircuitBreaker(
            provider="groq",
            model="test",
            failure_threshold=1,
            recovery_timeout=5,
            clock=clock,
        )
        breaker.record_failure()
        assert breaker.state == "open"
        clock.advance(6)
        breaker.before_call()
        assert breaker.state == "half_open"
        breaker.record_failure()
        assert breaker.state == "open"
        breaker.reset()
        assert breaker.state == "closed" and breaker.failure_count == 0
        snapshot = breaker.snapshot()
        assert snapshot["provider"] == "groq" and snapshot["state"] == "closed"

    def test_disabled_breaker_is_noop(self):
        breaker = CircuitBreaker(
            provider="ollama", model="test", enabled=False, failure_threshold=1
        )
        for _ in range(5):
            breaker.before_call()
            breaker.record_failure()
        assert breaker.state == "closed" and breaker.failure_count == 0

    def test_from_config_reads_loaded_config(self, monkeypatch):
        monkeypatch.setenv("LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3")
        monkeypatch.setenv("LLM_CIRCUIT_BREAKER_RECOVERY_SECONDS", "12.5")
        monkeypatch.setenv("LLM_CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS", "2")
        monkeypatch.setattr(config_module, "_config", Config(_env_file=None))
        breaker = CircuitBreaker.from_config("openai", "gpt-test")
        assert breaker.failure_threshold == 3
        assert breaker.recovery_timeout == 12.5
        assert breaker.half_open_max_calls == 2

        monkeypatch.setenv("LLM_CIRCUIT_BREAKER_ENABLED", "false")
        monkeypatch.setattr(config_module, "_config", Config(_env_file=None))
        assert CircuitBreaker.from_config("openai", "gpt-test").enabled is False


class TestProviderCircuitIntegration:
    def _openai(self, breaker: CircuitBreaker):
        from hippocampai.adapters.provider_openai import OpenAILLM

        llm = OpenAILLM.__new__(OpenAILLM)
        llm.model = "test-model"
        llm.client = MagicMock()
        llm.circuit_breaker = breaker
        return llm

    def test_openai_swallows_open_circuit_without_upstream_call(self):
        clock = FakeClock()
        breaker = CircuitBreaker(
            provider="openai",
            model="test-model",
            failure_threshold=2,
            recovery_timeout=10,
            clock=clock,
        )
        llm = self._openai(breaker)
        llm.client.chat.completions.create.side_effect = ConnectionError("down")
        assert llm.chat([{"role": "user", "content": "hi"}]) == ""
        assert llm.chat([{"role": "user", "content": "hi"}]) == ""
        assert breaker.state == "open"
        calls_after_failures = llm.client.chat.completions.create.call_count
        assert calls_after_failures == 6  # 3 attempts per failed logical call * 2

        result = llm.chat([{"role": "user", "content": "hi"}])
        assert result == ""
        assert llm.client.chat.completions.create.call_count == calls_after_failures
        telemetry = get_telemetry(enabled=True)
        last = list(telemetry.llm_invocations.values())[-1]
        assert last.status == "error"
        assert last.error_type == "circuit_open"

        clock.advance(11)
        llm.client.chat.completions.create.side_effect = None
        llm.client.chat.completions.create.return_value = _success_response("recovered")
        assert llm.chat([{"role": "user", "content": "hi"}]) == "recovered"
        assert breaker.state == "closed"

    def test_groq_raises_circuit_open_and_preserves_raise_contract(self):
        from hippocampai.adapters.provider_groq import GroqLLM

        clock = FakeClock()
        breaker = CircuitBreaker(
            provider="groq",
            model="test-model",
            failure_threshold=1,
            recovery_timeout=10,
            clock=clock,
        )
        llm = GroqLLM.__new__(GroqLLM)
        llm.model = "test-model"
        llm.client = MagicMock()
        llm.circuit_breaker = breaker
        llm.client.chat.completions.create.side_effect = ConnectionError("down")
        with pytest.raises(ConnectionError):
            llm.chat([{"role": "user", "content": "hi"}])
        assert breaker.state == "open"
        calls = llm.client.chat.completions.create.call_count
        with pytest.raises(CircuitOpenError):
            llm.chat([{"role": "user", "content": "hi"}])
        assert llm.client.chat.completions.create.call_count == calls

    def test_anthropic_and_ollama_short_circuit_before_upstream(self):
        from hippocampai.adapters.provider_anthropic import AnthropicLLM
        from hippocampai.adapters.provider_ollama import OllamaLLM

        anthropic_breaker = CircuitBreaker(
            provider="anthropic", model="claude", failure_threshold=1
        )
        anthropic = AnthropicLLM.__new__(AnthropicLLM)
        anthropic.model = "claude"
        anthropic.client = MagicMock()
        anthropic.circuit_breaker = anthropic_breaker
        anthropic.client.messages.create.side_effect = ConnectionError("down")
        assert anthropic.chat([{"role": "user", "content": "hi"}]) == ""
        assert anthropic_breaker.state == "open"
        calls = anthropic.client.messages.create.call_count
        assert anthropic.chat([{"role": "user", "content": "hi"}]) == ""
        assert anthropic.client.messages.create.call_count == calls

        ollama_breaker = CircuitBreaker(provider="ollama", model="llama", failure_threshold=1)
        ollama = OllamaLLM.__new__(OllamaLLM)
        ollama.model = "llama"
        ollama.base_url = "http://127.0.0.1:11434"
        ollama.circuit_breaker = ollama_breaker
        with pytest.raises(CircuitOpenError):
            ollama_breaker.record_failure()
            ollama_breaker.before_call()

        # A lazily created breaker for __new__-built objects remains functional.
        assert isinstance(
            ensure_circuit_breaker(llm := OllamaLLM.__new__(OllamaLLM), "ollama", "m"),
            CircuitBreaker,
        )
        del llm


def test_circuit_open_error_classified_for_telemetry():
    error = CircuitOpenError("openai", "gpt", 5.0)
    error_type, retry_reason = classify_llm_error(error)
    assert error_type == "circuit_open"
    assert retry_reason == "circuit_open"
