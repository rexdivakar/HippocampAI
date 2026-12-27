"""Ollama LLM adapter."""

import json
import logging
import os
import time
from collections.abc import Iterator
from typing import Optional, cast

import httpx

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.adapters.resilience import CircuitOpenError, ensure_circuit_breaker
from hippocampai.telemetry import (
    UpstreamMetadata,
    classify_llm_error,
    finalize_llm_invocation,
    get_telemetry,
    llm_attempt,
    llm_invocation,
    sanitize_error_message,
)
from hippocampai.utils.retry import get_llm_retry_decorator

logger = logging.getLogger(__name__)


class OllamaLLM(BaseLLM):
    """Ollama local LLM adapter."""

    timeout = 60.0

    def __init__(
        self, model: str = "qwen2.5:7b-instruct", base_url: str = "http://localhost:11434"
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "60"))
        self.circuit_breaker = ensure_circuit_breaker(self, "ollama", model)
        logger.info(f"Initialized Ollama: {model} at {base_url}")

    def configure_runtime(
        self,
        provider_name: str,
        *,
        timeout_seconds: Optional[float] = None,
        stream_timeout_seconds: Optional[float] = None,
    ) -> None:
        if timeout_seconds is not None and timeout_seconds > 0:
            self.timeout = float(timeout_seconds)

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Generate completion (with automatic retry on transient failures).

        Each retry attempt is recorded as a separate upstream attempt under
        one logical invocation; on total failure this still returns "" to
        preserve existing caller behavior.
        """
        with llm_invocation(
            provider="ollama", requested_model=self.model, operation="generate"
        ) as invocation_id:
            breaker = ensure_circuit_breaker(self, "ollama", self.model)
            try:
                breaker.before_call()
                result: str = self._generate_with_retry(prompt, system, max_tokens, temperature)
                breaker.record_success()
                return result
            except Exception as e:
                if not isinstance(e, CircuitOpenError):
                    breaker.record_failure()
                logger.error(f"Ollama generate failed: {e}")
                error_type, _ = classify_llm_error(e)
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return ""

    @get_llm_retry_decorator(max_attempts=3, min_wait=2, max_wait=10)
    def _generate_with_retry(
        self,
        prompt: str,
        system: Optional[str],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """One upstream attempt at a generate call. Tenacity re-invokes this
        whole function on each retry, so each call is exactly one attempt."""
        with llm_attempt(provider="ollama", requested_model=self.model) as attempt:
            url = f"{self.base_url}/api/generate"
            payload = {
                "model": self.model,
                "prompt": prompt,
                "system": system or "",
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            attempt.apply_metadata(UpstreamMetadata.from_ollama_response(data))
            attempt.finish_reason = data.get("done_reason")
            return cast(str, data["response"])

    def chat(
        self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """Chat completion (with automatic retry on transient failures).

        Each retry attempt is recorded as a separate upstream attempt under
        one logical invocation; on total failure this still returns "" to
        preserve existing caller behavior.
        """
        with llm_invocation(
            provider="ollama", requested_model=self.model, operation="chat"
        ) as invocation_id:
            breaker = ensure_circuit_breaker(self, "ollama", self.model)
            try:
                breaker.before_call()
                result: str = self._chat_with_retry(messages, max_tokens, temperature)
                breaker.record_success()
                return result
            except Exception as e:
                if not isinstance(e, CircuitOpenError):
                    breaker.record_failure()
                logger.error(f"Ollama chat failed: {e}")
                error_type, _ = classify_llm_error(e)
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return ""

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Stream chat completion chunks from Ollama's newline-delimited JSON API."""
        with llm_invocation(
            provider="ollama",
            requested_model=self.model,
            operation="chat",
            streaming=True,
        ) as invocation_id:
            breaker = ensure_circuit_breaker(self, "ollama", self.model)
            try:
                breaker.before_call()
            except CircuitOpenError as e:
                logger.error(f"Ollama streaming chat rejected: {e}")
                error_type, _ = classify_llm_error(e)
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return
            stream_started = time.perf_counter()
            yielded = False
            try:
                with llm_attempt(provider="ollama", requested_model=self.model) as attempt:
                    url = f"{self.base_url}/api/chat"
                    payload = {
                        "model": self.model,
                        "messages": messages,
                        "stream": True,
                        "options": {"num_predict": max_tokens, "temperature": temperature},
                    }
                    with httpx.Client(timeout=self.timeout) as client:
                        with client.stream("POST", url, json=payload) as response:
                            response.raise_for_status()
                            for line in response.iter_lines():
                                if not line:
                                    continue
                                text = line if isinstance(line, str) else line.decode("utf-8")
                                data = json.loads(text)
                                content = (data.get("message") or {}).get("content")
                                if content:
                                    if not yielded:
                                        yielded = True
                                        invocation = get_telemetry().get_llm_invocation(
                                            invocation_id
                                        )
                                        if invocation is not None:
                                            invocation.time_to_first_token_ms = (
                                                time.perf_counter() - stream_started
                                            ) * 1000
                                    yield content
                                if data.get("done"):
                                    attempt.apply_metadata(
                                        UpstreamMetadata.from_ollama_response(data)
                                    )
                                    attempt.finish_reason = data.get("done_reason")
                breaker.record_success()
            except Exception as e:
                breaker.record_failure()
                logger.error(f"Ollama streaming chat failed: {e}")
                error_type, _ = classify_llm_error(e)
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type=error_type,
                    error_message=sanitize_error_message(str(e)),
                )
                return

    @get_llm_retry_decorator(max_attempts=3, min_wait=2, max_wait=10)
    def _chat_with_retry(
        self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """One upstream attempt at a chat completion. Tenacity re-invokes this
        whole function on each retry, so each call is exactly one attempt."""
        with llm_attempt(provider="ollama", requested_model=self.model) as attempt:
            url = f"{self.base_url}/api/chat"
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            attempt.apply_metadata(UpstreamMetadata.from_ollama_response(data))
            attempt.finish_reason = data.get("done_reason")
            return cast(str, data["message"]["content"])
