"""OpenAI LLM adapter."""

import logging
import time
from collections.abc import Iterator
from typing import Any, Optional, cast

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.adapters.resilience import CircuitOpenError, ensure_circuit_breaker
from hippocampai.telemetry import (
    UpstreamMetadata,
    classify_llm_error,
    get_telemetry,
    llm_attempt,
    llm_invocation,
    sanitize_error_message,
)
from hippocampai.utils.retry import get_llm_retry_decorator

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """OpenAI LLM adapter."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", base_url: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.circuit_breaker = ensure_circuit_breaker(self, "openai", model)
        logger.info(f"Initialized OpenAI: {model}")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Generate completion."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        result: str = self.chat(messages, max_tokens, temperature)
        return result

    def chat(
        self, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """Chat completion (with automatic retry on transient failures).

        Each retry attempt is recorded as a separate upstream attempt under
        one logical invocation; on total failure this still returns "" to
        preserve existing caller behavior.
        """
        with llm_invocation(
            provider="openai", requested_model=self.model, operation="chat"
        ) as invocation_id:
            breaker = ensure_circuit_breaker(self, "openai", self.model)
            try:
                breaker.before_call()
                result: str = self._chat_with_retry(messages, max_tokens, temperature)
                breaker.record_success()
                return result
            except Exception as e:
                if not isinstance(e, CircuitOpenError):
                    breaker.record_failure()
                logger.error("OpenAI chat failed: %s", type(e).__name__)
                error_type, _ = classify_llm_error(e)
                get_telemetry().end_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return ""

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Stream chat completion chunks (OpenAI streaming API)."""
        with llm_invocation(
            provider="openai",
            requested_model=self.model,
            operation="chat",
            streaming=True,
        ) as invocation_id:
            breaker = ensure_circuit_breaker(self, "openai", self.model)
            try:
                breaker.before_call()
            except CircuitOpenError as e:
                logger.error("OpenAI streaming chat rejected: %s", type(e).__name__)
                error_type, _ = classify_llm_error(e)
                get_telemetry().end_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return
            stream_started = time.perf_counter()
            yielded = False
            try:
                with llm_attempt(provider="openai", requested_model=self.model) as attempt:
                    stream = self.client.chat.completions.create(
                        model=self.model,
                        messages=cast("Any", messages),
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stream=True,
                    )
                    for chunk in stream:
                        usage = getattr(chunk, "usage", None)
                        if usage is not None and getattr(chunk, "id", None):
                            attempt.apply_metadata(UpstreamMetadata.from_openai_response(chunk))
                        choices = getattr(chunk, "choices", None) or []
                        if not choices:
                            continue
                        choice = choices[0]
                        finish_reason = getattr(choice, "finish_reason", None)
                        if finish_reason:
                            attempt.finish_reason = finish_reason
                        delta = getattr(choice, "delta", None)
                        content = getattr(delta, "content", None) if delta else None
                        if content:
                            if not yielded:
                                yielded = True
                                invocation = get_telemetry().get_llm_invocation(invocation_id)
                                if invocation is not None:
                                    invocation.time_to_first_token_ms = (
                                        time.perf_counter() - stream_started
                                    ) * 1000
                            yield content
                breaker.record_success()
            except Exception as e:
                breaker.record_failure()
                logger.error("OpenAI streaming chat failed: %s", type(e).__name__)
                error_type, _ = classify_llm_error(e)
                get_telemetry().end_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return

    @get_llm_retry_decorator(max_attempts=3, min_wait=2, max_wait=10)
    def _chat_with_retry(
        self, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """One upstream attempt at a chat completion. Tenacity re-invokes this
        whole function on each retry, so each call is exactly one attempt."""
        with llm_attempt(provider="openai", requested_model=self.model) as attempt:
            # Cast to proper type for OpenAI API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=cast("Any", messages),  # Type-safe cast for dict compatibility
                max_tokens=max_tokens,
                temperature=temperature,
            )
            attempt.apply_metadata(UpstreamMetadata.from_openai_response(response))
            if response.choices:
                attempt.finish_reason = getattr(response.choices[0], "finish_reason", None)
            content = response.choices[0].message.content
            return content if content is not None else ""
