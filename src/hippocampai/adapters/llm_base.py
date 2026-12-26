"""Base LLM adapter interface."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Optional


class BaseLLM(ABC):
    """Base interface for LLM providers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Generate text completion."""

    @abstractmethod
    def chat(
        self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """Chat completion."""

    def stream_chat(
        self, messages: list[dict[str, str]], max_tokens: int = 512, temperature: float = 0.0
    ) -> Iterator[str]:
        """Stream chat completion chunks.

        Default implementation preserves compatibility for custom adapters by
        yielding the single final response from ``chat`` when non-empty.
        """
        result = self.chat(messages, max_tokens=max_tokens, temperature=temperature)
        if result:
            yield result
