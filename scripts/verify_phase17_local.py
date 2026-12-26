#!/usr/bin/env python3
"""Local Phase 17 verification: provider streaming and explicit fallback chains."""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


class StubLLM:
    def __init__(self, chat_result="", stream_chunks=None, fail=False):
        self.chat_result = chat_result
        self.stream_chunks = stream_chunks or []
        self.fail = fail

    def generate(self, prompt, system=None, max_tokens=512, temperature=0.0):
        if self.fail:
            raise ConnectionError("down")
        return self.chat_result

    def chat(self, messages, max_tokens=512, temperature=0.0):
        if self.fail:
            raise ConnectionError("down")
        return self.chat_result

    def stream_chat(self, messages, max_tokens=512, temperature=0.0):
        if self.fail:
            raise ConnectionError("down")
        yield from self.stream_chunks


def main() -> int:
    time.sleep = lambda seconds: None
    import hippocampai.telemetry as telemetry_module
    from hippocampai.adapters import factory
    from hippocampai.adapters.fallback import FallbackLLM
    from hippocampai.adapters.resilience import CircuitBreaker
    from hippocampai.config import Config
    from hippocampai.telemetry import get_telemetry

    telemetry_module._global_telemetry = None
    from hippocampai.adapters.provider_openai import OpenAILLM

    def chunk(content=None, finish_reason=None):
        delta = SimpleNamespace(content=content) if content is not None else SimpleNamespace()
        choices = (
            [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
            if content or finish_reason
            else []
        )
        return SimpleNamespace(choices=choices, usage=None, id=None, model="test-model")

    llm = OpenAILLM.__new__(OpenAILLM)
    llm.model = "test-model"
    llm.client = MagicMock()
    llm.client.chat.completions.create.return_value = [
        chunk("Hel"),
        chunk("lo", finish_reason="stop"),
    ]
    chunks = list(llm.stream_chat([{"role": "user", "content": "hi"}]))
    invocation = list(get_telemetry().llm_invocations.values())[-1]
    check(
        chunks == ["Hel", "lo"]
        and llm.client.chat.completions.create.call_args.kwargs["stream"] is True
        and invocation.streaming is True
        and invocation.time_to_first_token_ms is not None
        and invocation.finish_reason == "stop",
        "OpenAI stream_chat yields chunks and records telemetry TTFT/streaming flag",
    )

    breaker = CircuitBreaker(provider="openai", model="test-model", failure_threshold=1)
    breaker.record_failure()
    blocked = OpenAILLM.__new__(OpenAILLM)
    blocked.model = "test-model"
    blocked.client = MagicMock()
    blocked.circuit_breaker = breaker
    check(
        list(blocked.stream_chat([{"role": "user", "content": "hi"}])) == []
        and blocked.client.chat.completions.create.call_count == 0,
        "open breaker rejects streaming call without upstream request",
    )

    fallback = StubLLM(chat_result="fallback answer", stream_chunks=["fall", "back"])
    llm_pair = FallbackLLM(StubLLM(chat_result=""), fallback)
    check(
        llm_pair.chat([{"role": "user", "content": "hi"}]) == "fallback answer"
        and llm_pair.last_provider_used == "fallback",
        "fallback wrapper retries fallback provider on empty primary output",
    )
    check(
        FallbackLLM(StubLLM(fail=True), fallback).generate("prompt") == "fallback answer",
        "fallback wrapper retries fallback provider on primary exception",
    )
    primary_ok = StubLLM(chat_result="primary answer")
    check(
        FallbackLLM(primary_ok, fallback).chat([{"role": "user", "content": "hi"}])
        == "primary answer",
        "fallback wrapper preserves primary answer without calling fallback",
    )
    check(
        list(llm_pair.stream_chat([{"role": "user", "content": "hi"}])) == ["fall", "back"]
        and llm_pair.last_provider_used == "fallback",
        "fallback stream uses fallback provider when primary yields no content",
    )
    check(
        FallbackLLM(StubLLM(fail=True), StubLLM(fail=True)).chat(
            [{"role": "user", "content": "hi"}]
        )
        == "",
        "fallback wrapper returns empty when both providers fail",
    )

    primary_cls = MagicMock()
    fallback_cls = MagicMock()
    original_openai = factory.OpenAILLM
    original_anthropic = factory.AnthropicLLM
    factory.OpenAILLM = primary_cls
    factory.AnthropicLLM = fallback_cls
    try:
        os.environ["OPENAI_API_KEY"] = "primary-key"
        os.environ["ANTHROPIC_API_KEY"] = "fallback-key"
        config = Config(_env_file=None)
        config.llm_provider = "openai"
        config.llm_model = "gpt-primary"
        config.allow_cloud = True
        config.llm_fallback_provider = "anthropic"
        config.llm_fallback_model = "claude-fallback"
        chain = factory.create_llm(config)
        check(
            isinstance(chain, FallbackLLM)
            and chain.primary is primary_cls.return_value
            and chain.fallback is fallback_cls.return_value,
            "factory constructs explicit primary/fallback chain from config",
        )
        del os.environ["ANTHROPIC_API_KEY"]
        config2 = Config(_env_file=None)
        config2.llm_provider = "openai"
        config2.llm_model = "gpt-primary"
        config2.allow_cloud = True
        config2.llm_fallback_provider = "anthropic"
        primary_cls.reset_mock()
        check(
            factory.create_llm(config2) is primary_cls.return_value,
            "missing fallback key leaves primary-only provider without silent substitution",
        )
    finally:
        factory.OpenAILLM = original_openai
        factory.AnthropicLLM = original_anthropic
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("ANTHROPIC_API_KEY", None)
        telemetry_module._global_telemetry = None

    print("Phase 17 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
