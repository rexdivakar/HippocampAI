"""Explicit fallback wrapper for primary/fallback LLM provider chains."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Optional

from hippocampai.adapters.llm_base import BaseLLM

logger = logging.getLogger(__name__)


class FallbackLLM(BaseLLM):
    """Try the configured primary adapter, falling back on failure/empty output.

    This is only created when ``LLM_FALLBACK_PROVIDER`` is explicitly configured
    and both adapters were successfully constructed; it never invents a provider
    or substitutes one when cloud access is disabled.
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

    def _invoke(self, method: str, *args: Any, **kwargs: Any) -> str:
        try:
            result = getattr(self.primary, method)(*args, **kwargs)
            if result:
                self.last_provider_used = "primary"
                return str(result)
            logger.warning(
                "Primary LLM provider %s returned empty output; trying fallback %s",
                self.primary_name,
                self.fallback_name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Primary LLM provider %s failed (%s); trying fallback %s",
                self.primary_name,
                type(exc).__name__,
                self.fallback_name,
            )
        try:
            result = getattr(self.fallback, method)(*args, **kwargs)
            if result:
                self.last_provider_used = "fallback"
                return str(result)
            logger.warning("Fallback LLM provider %s returned empty output", self.fallback_name)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Fallback LLM provider %s failed (%s)",
                self.fallback_name,
                type(exc).__name__,
            )
        self.last_provider_used = "none"
        return ""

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
        )

    def chat(
        self, messages: list[dict[str, Any]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        return self._invoke("chat", messages, max_tokens=max_tokens, temperature=temperature)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        self.last_provider_used = None
        yielded = False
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
            logger.warning(
                "Primary LLM stream %s yielded no content; trying fallback %s",
                self.primary_name,
                self.fallback_name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Primary LLM stream %s failed (%s); trying fallback %s",
                self.primary_name,
                type(exc).__name__,
                self.fallback_name,
            )
            if yielded:
                logger.error("Primary LLM stream failed after emitting chunks; not retrying")
                return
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
