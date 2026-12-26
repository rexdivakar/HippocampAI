"""Explicit fallback wrapper for primary/fallback LLM provider chains."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Optional

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.telemetry import (
    finalize_llm_invocation,
    llm_invocation,
    pending_llm_fallback_reason,
    reuse_current_llm_invocation,
)

logger = logging.getLogger(__name__)


class FallbackLLM(BaseLLM):
    """Try the configured primary adapter, falling back on failure/empty output.

    This is only created when ``LLM_FALLBACK_PROVIDER`` is explicitly configured
    and both adapters were successfully constructed; it never invents a provider
    or substitutes one when cloud access is disabled.

    Primary and fallback provider attempts are stitched into one logical
    telemetry invocation so token/cost/latency totals and fallback counts
    describe the entire request rather than two unrelated calls.
    """

    def __init__(
        self,
        primary: BaseLLM,
        fallback: BaseLLM,
        *,
        primary_name: str = "primary",
        fallback_name: str = "fallback",
        primary_model: Optional[str] = None,
        fallback_model: Optional[str] = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.last_provider_used: Optional[str] = None

    def _effective_model(self) -> str:
        return (
            self.primary_model
            or getattr(self.primary, "model", None)
            or self.fallback_model
            or getattr(self.fallback, "model", None)
            or "unknown"
        )

    def _invoke(self, method: str, *args: Any, operation: str, **kwargs: Any) -> str:
        self.last_provider_used = None
        result_text = ""
        with llm_invocation(
            provider=self.primary_name,
            requested_model=self._effective_model(),
            operation=operation,
        ) as invocation_id:
            with reuse_current_llm_invocation():
                fallback_reason: Optional[str] = None
                try:
                    result = getattr(self.primary, method)(*args, **kwargs)
                    if result:
                        self.last_provider_used = "primary"
                        result_text = str(result)
                    else:
                        fallback_reason = "primary_empty"
                        logger.warning(
                            "Primary LLM provider %s returned empty output; trying fallback %s",
                            self.primary_name,
                            self.fallback_name,
                        )
                except Exception as exc:  # noqa: BLE001
                    fallback_reason = "primary_error"
                    logger.warning(
                        "Primary LLM provider %s failed (%s); trying fallback %s",
                        self.primary_name,
                        type(exc).__name__,
                        self.fallback_name,
                    )

                if fallback_reason is not None:
                    with pending_llm_fallback_reason(fallback_reason):
                        try:
                            result = getattr(self.fallback, method)(*args, **kwargs)
                            if result:
                                self.last_provider_used = "fallback"
                                result_text = str(result)
                            else:
                                logger.warning(
                                    "Fallback LLM provider %s returned empty output",
                                    self.fallback_name,
                                )
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "Fallback LLM provider %s failed (%s)",
                                self.fallback_name,
                                type(exc).__name__,
                            )
                if self.last_provider_used is None:
                    self.last_provider_used = "none"
            if self.last_provider_used == "none":
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type="all_providers_failed",
                    error_message="All configured LLM providers failed or returned empty output",
                )
        return result_text

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        return self._invoke(
            "generate",
            prompt,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            operation="generate",
        )

    def chat(
        self, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        return self._invoke(
            "chat",
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            operation="chat",
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        self.last_provider_used = None
        with llm_invocation(
            provider=self.primary_name,
            requested_model=self._effective_model(),
            operation="chat",
            streaming=True,
        ) as invocation_id:
            with reuse_current_llm_invocation():
                yielded = False
                fallback_reason: Optional[str] = None
                try:
                    for chunk in self.primary.stream_chat(
                        messages, max_tokens=max_tokens, temperature=temperature
                    ):
                        if chunk:
                            yielded = True
                            self.last_provider_used = "primary"
                            yield chunk
                    if yielded:
                        return
                    fallback_reason = "primary_empty"
                    logger.warning(
                        "Primary LLM stream %s yielded no content; trying fallback %s",
                        self.primary_name,
                        self.fallback_name,
                    )
                except Exception as exc:  # noqa: BLE001
                    if yielded:
                        logger.error(
                            "Primary LLM stream failed after emitting chunks; not retrying"
                        )
                        return
                    fallback_reason = "primary_error"
                    logger.warning(
                        "Primary LLM stream %s failed (%s); trying fallback %s",
                        self.primary_name,
                        type(exc).__name__,
                        self.fallback_name,
                    )

                if fallback_reason is not None:
                    with pending_llm_fallback_reason(fallback_reason):
                        try:
                            for chunk in self.fallback.stream_chat(
                                messages, max_tokens=max_tokens, temperature=temperature
                            ):
                                if chunk:
                                    self.last_provider_used = "fallback"
                                    yield chunk
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "Fallback LLM stream %s failed (%s)",
                                self.fallback_name,
                                type(exc).__name__,
                            )
                if self.last_provider_used is None:
                    self.last_provider_used = "none"
            if self.last_provider_used == "none":
                finalize_llm_invocation(
                    invocation_id,
                    status="error",
                    error_type="all_providers_failed",
                    error_message="All configured LLM providers failed or returned empty output",
                )
