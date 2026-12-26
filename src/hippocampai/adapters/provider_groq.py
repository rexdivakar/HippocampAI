"""Groq LLM adapter (OpenAI-compatible API)."""

import logging
from typing import Any, Optional, cast

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.adapters.resilience import CircuitOpenError, ensure_circuit_breaker
from hippocampai.telemetry import UpstreamMetadata, llm_attempt, llm_invocation
from hippocampai.utils.retry import get_llm_retry_decorator

logger = logging.getLogger(__name__)


class GroqLLM(BaseLLM):
    """Groq LLM adapter using OpenAI-compatible API."""

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.groq.com/openai/v1"):
        """Initialize Groq LLM client.

        Args:
            api_key: Groq API key
            model: Any Groq model name. Currently supported models include:
                   - llama-3.3-70b-versatile (recommended for quality)
                   - llama-3.1-8b-instant (recommended for speed)
                   - mixtral-8x7b-32768 (large context window)
                   - gemma2-9b-it (Google's Gemma)
                   See https://console.groq.com/docs/models for latest models
            base_url: Groq API base URL (OpenAI-compatible)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required for Groq: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0)
        self.model = model
        self.circuit_breaker = ensure_circuit_breaker(self, "groq", model)
        logger.info(f"Initialized Groq LLM: {model}")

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
        """Chat completion (with automatic retry on rate limits and transient
        failures). Each retry attempt is recorded as a separate upstream
        attempt under one logical invocation; raises on total failure, as
        before."""
        with llm_invocation(provider="groq", requested_model=self.model, operation="chat"):
            breaker = ensure_circuit_breaker(self, "groq", self.model)
            breaker.before_call()
            try:
                result: str = self._chat_with_retry(messages, max_tokens, temperature)
            except Exception as exc:
                if not isinstance(exc, CircuitOpenError):
                    breaker.record_failure()
                raise
            breaker.record_success()
            return result

    @get_llm_retry_decorator(max_attempts=3, min_wait=2, max_wait=20)
    def _chat_with_retry(
        self, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """One upstream attempt at a chat completion. Tenacity re-invokes this
        whole function on each retry, so each call is exactly one attempt."""
        with llm_attempt(provider="groq", requested_model=self.model) as attempt:
            try:
                # Cast to proper type for OpenAI API
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=cast("Any", messages),  # Type-safe cast for dict compatibility
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                logger.error(f"Groq chat failed: {e}")
                raise
            attempt.apply_metadata(UpstreamMetadata.from_openai_response(response))
            if response.choices:
                attempt.finish_reason = getattr(response.choices[0], "finish_reason", None)
            content = response.choices[0].message.content
            return content if content is not None else ""
