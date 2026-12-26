"""Tests for Phase 17 provider streaming APIs and explicit fallback chains."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import hippocampai.config as config_module
import hippocampai.telemetry as telemetry_module
from hippocampai.adapters import factory
from hippocampai.adapters.fallback import FallbackLLM
from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.config import Config
from hippocampai.telemetry import get_telemetry

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _telemetry(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    telemetry_module._global_telemetry = None
    yield
    telemetry_module._global_telemetry = None


def _chunk(content=None, finish_reason=None, usage=None, chunk_id=None, model="test-model"):
    delta = SimpleNamespace(content=content) if content is not None else SimpleNamespace()
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(
        choices=[choice] if content is not None or finish_reason else [],
        usage=usage,
        id=chunk_id,
        model=model,
    )


class _FinalAnthropicStream:
    def __init__(self, texts, final_message):
        self.text_stream = iter(texts)
        self._final_message = final_message

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return self._final_message


class TestOpenAIStreaming:
    def _llm(self, breaker=None):
        from hippocampai.adapters.provider_openai import OpenAILLM

        llm = OpenAILLM.__new__(OpenAILLM)
        llm.model = "test-model"
        llm.client = MagicMock()
        if breaker is not None:
            llm.circuit_breaker = breaker
        return llm

    def test_stream_chat_yields_chunks_and_records_ttft(self):
        llm = self._llm()
        llm.client.chat.completions.create.return_value = [
            _chunk(content="Hel"),
            _chunk(content="lo", finish_reason="stop"),
        ]
        chunks = list(llm.stream_chat([{"role": "user", "content": "hi"}]))
        assert chunks == ["Hel", "lo"]
        assert llm.client.chat.completions.create.call_args.kwargs["stream"] is True
        telemetry = get_telemetry()
        invocation = list(telemetry.llm_invocations.values())[-1]
        assert invocation.streaming is True
        assert invocation.status == "success"
        assert invocation.time_to_first_token_ms is not None
        assert invocation.time_to_first_token_ms >= 0
        assert invocation.total_attempts == 1
        assert invocation.finish_reason == "stop"

    def test_stream_chat_swallows_upstream_error(self):
        llm = self._llm()
        llm.client.chat.completions.create.side_effect = ConnectionError("down")
        assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == []
        invocation = list(get_telemetry().llm_invocations.values())[-1]
        assert invocation.streaming is True
        assert invocation.status == "error"
        assert invocation.error_type == "connection_error"

    def test_open_circuit_rejects_stream_without_upstream_call(self):
        from hippocampai.adapters.resilience import CircuitBreaker

        breaker = CircuitBreaker(provider="openai", model="test-model", failure_threshold=1)
        breaker.record_failure()
        llm = self._llm(breaker)
        assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == []
        llm.client.chat.completions.create.assert_not_called()
        invocation = list(get_telemetry().llm_invocations.values())[-1]
        assert invocation.status == "error"
        assert invocation.error_type == "circuit_open"


class TestAnthropicAndOllamaStreaming:
    def test_anthropic_stream_chat_records_usage(self):
        from hippocampai.adapters.provider_anthropic import AnthropicLLM

        usage = SimpleNamespace(input_tokens=4, output_tokens=3, cache_read_input_tokens=None)
        final = SimpleNamespace(
            id="msg_1", model="claude-test", usage=usage, stop_reason="end_turn"
        )
        llm = AnthropicLLM.__new__(AnthropicLLM)
        llm.model = "claude-test"
        llm.client = MagicMock()
        llm.client.messages.stream.return_value = _FinalAnthropicStream(["Hi ", "there"], final)
        chunks = list(llm.stream_chat([{"role": "user", "content": "hi"}], system="sys"))
        assert chunks == ["Hi ", "there"]
        kwargs = llm.client.messages.stream.call_args.kwargs
        assert kwargs["system"] == "sys"
        invocation = list(get_telemetry().llm_invocations.values())[-1]
        assert invocation.streaming is True
        assert invocation.input_tokens == 4 and invocation.output_tokens == 3
        assert invocation.finish_reason == "end_turn"

    def test_ollama_stream_chat_parses_newline_json(self, monkeypatch):
        from hippocampai.adapters.provider_ollama import OllamaLLM

        lines = [
            '{"message":{"content":"Hello "},"done":false}',
            '{"message":{"content":"world"},"done":true,"done_reason":"stop",'
            '"prompt_eval_count":5,"eval_count":2}',
        ]

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self):
                return iter(lines)

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method, url, json=None):
                assert method == "POST" and json["stream"] is True
                return FakeResponse()

        monkeypatch.setattr("hippocampai.adapters.provider_ollama.httpx.Client", FakeClient)
        llm = OllamaLLM.__new__(OllamaLLM)
        llm.model = "llama-test"
        llm.base_url = "http://127.0.0.1:11434"
        chunks = list(llm.stream_chat([{"role": "user", "content": "hi"}]))
        assert chunks == ["Hello ", "world"]
        invocation = list(get_telemetry().llm_invocations.values())[-1]
        assert invocation.streaming is True
        assert invocation.input_tokens == 5 and invocation.output_tokens == 2
        assert invocation.finish_reason == "stop"


class StubLLM(BaseLLM):
    def __init__(self, chat_result="", stream_chunks=None, fail=False):
        self.chat_result = chat_result
        self.stream_chunks = stream_chunks or []
        self.fail = fail
        self.chat_calls = 0
        self.generate_calls = 0
        self.stream_calls = 0

    def generate(self, prompt, system=None, max_tokens=512, temperature=0.0):
        self.generate_calls += 1
        if self.fail:
            raise ConnectionError("down")
        return self.chat_result

    def chat(self, messages, max_tokens=512, temperature=0.0):
        self.chat_calls += 1
        if self.fail:
            raise ConnectionError("down")
        return self.chat_result

    def stream_chat(self, messages, max_tokens=512, temperature=0.0):
        self.stream_calls += 1
        if self.fail:
            raise ConnectionError("down")
        yield from self.stream_chunks


class TestFallbackLLM:
    def test_chat_and_generate_fall_back_on_empty_and_error(self):
        fallback = StubLLM(chat_result="fallback answer")
        primary = StubLLM(chat_result="")
        llm = FallbackLLM(primary, fallback, primary_name="openai", fallback_name="anthropic")
        assert llm.chat([{"role": "user", "content": "hi"}]) == "fallback answer"
        assert llm.last_provider_used == "fallback"
        assert primary.chat_calls == 1 and fallback.chat_calls == 1

        failing = StubLLM(fail=True)
        llm2 = FallbackLLM(failing, fallback, primary_name="groq", fallback_name="ollama")
        assert llm2.generate("prompt") == "fallback answer"
        assert llm2.last_provider_used == "fallback"

        healthy = StubLLM(chat_result="primary answer")
        llm3 = FallbackLLM(healthy, fallback)
        assert llm3.chat([{"role": "user", "content": "hi"}]) == "primary answer"
        assert llm3.last_provider_used == "primary"
        assert fallback.chat_calls == 1  # fallback untouched for primary success

    def test_both_failures_return_empty_and_track_none(self):
        llm = FallbackLLM(StubLLM(fail=True), StubLLM(fail=True))
        assert llm.chat([{"role": "user", "content": "hi"}]) == ""
        assert llm.last_provider_used == "none"

    def test_stream_falls_back_only_when_primary_yields_nothing(self):
        fallback = StubLLM(stream_chunks=["fall", "back"])
        primary = StubLLM(stream_chunks=[])
        llm = FallbackLLM(primary, fallback)
        assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == ["fall", "back"]
        assert llm.last_provider_used == "fallback"

        primary_ok = StubLLM(stream_chunks=["pri", "mary"])
        llm2 = FallbackLLM(primary_ok, fallback)
        assert list(llm2.stream_chat([{"role": "user", "content": "hi"}])) == ["pri", "mary"]
        assert llm2.last_provider_used == "primary"

    def test_stream_does_not_duplicate_fallback_after_partial_primary_output(self):
        class PartialPrimary(StubLLM):
            def stream_chat(self, messages, max_tokens=512, temperature=0.0):
                yield "partial"
                raise ConnectionError("mid-stream failure")

        fallback = StubLLM(stream_chunks=["should-not-appear"])
        llm = FallbackLLM(PartialPrimary(), fallback)
        assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == ["partial"]
        assert llm.last_provider_used == "primary"


class TestFallbackFactory:
    def test_explicit_fallback_chain_builds_wrapper(self, monkeypatch):
        primary_cls = MagicMock(name="OpenAILLM")
        fallback_cls = MagicMock(name="AnthropicLLM")
        monkeypatch.setattr(factory, "OpenAILLM", primary_cls)
        monkeypatch.setattr(factory, "AnthropicLLM", fallback_cls)
        monkeypatch.setenv("OPENAI_API_KEY", "primary-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fallback-key")
        config = Config(_env_file=None)
        config.llm_provider = "openai"
        config.llm_model = "gpt-primary"
        config.allow_cloud = True
        config.llm_fallback_provider = "anthropic"
        config.llm_fallback_model = "claude-fallback"
        llm = factory.create_llm(config)
        assert isinstance(llm, FallbackLLM)
        assert llm.primary is primary_cls.return_value
        assert llm.fallback is fallback_cls.return_value
        primary_cls.assert_called_once_with(api_key="primary-key", model="gpt-primary")
        fallback_cls.assert_called_once_with(api_key="fallback-key", model="claude-fallback")

    def test_fallback_requires_explicit_cloud_consent_or_key(self, monkeypatch):
        primary_cls = MagicMock()
        monkeypatch.setattr(factory, "OpenAILLM", primary_cls)
        monkeypatch.setenv("OPENAI_API_KEY", "primary-key")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        config = Config(_env_file=None)
        config.llm_provider = "openai"
        config.llm_model = "gpt-primary"
        config.allow_cloud = True
        config.llm_fallback_provider = "anthropic"
        llm = factory.create_llm(config)
        assert llm is primary_cls.return_value  # missing fallback key -> primary only

        config.allow_cloud = False
        config.llm_fallback_provider = "openai"
        assert factory.create_llm(config) is None
        primary_cls.assert_called_once()

    def test_identity_fallback_and_unconfigured_keep_primary(self, monkeypatch):
        primary_cls = MagicMock()
        monkeypatch.setattr(factory, "OpenAILLM", primary_cls)
        monkeypatch.setenv("OPENAI_API_KEY", "primary-key")
        config = Config(_env_file=None)
        config.llm_provider = "openai"
        config.llm_model = "gpt-primary"
        config.allow_cloud = True
        assert factory.create_llm(config) is primary_cls.return_value
        config.llm_fallback_provider = "openai"
        config.llm_fallback_model = "gpt-primary"
        assert factory.create_llm(config) is primary_cls.return_value
        assert primary_cls.call_count == 2

    def test_config_env_fallback_fields(self, monkeypatch):
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "anthropic")
        monkeypatch.setenv("LLM_FALLBACK_MODEL", "claude-test")
        config = Config(_env_file=None)
        assert config.llm_fallback_provider == "anthropic"
        assert config.llm_fallback_model == "claude-test"
        assert config_module.Config is Config
