"""Single model-provider selection policy for SDK, API and classifiers."""

import os
from typing import Optional
from urllib.parse import urlsplit

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.adapters.provider_anthropic import AnthropicLLM
from hippocampai.adapters.provider_groq import GroqLLM
from hippocampai.adapters.provider_ollama import OllamaLLM
from hippocampai.adapters.provider_openai import OpenAILLM
from hippocampai.config import Config


def create_llm(config: Config) -> Optional[BaseLLM]:
    """Create the selected adapter. Never silently substitute another provider."""
    provider = config.llm_provider.strip().lower()
    if provider == "none":
        return None
    if provider == "ollama":
        return OllamaLLM(model=config.llm_model, base_url=config.llm_base_url)
    if not config.allow_cloud:
        return None

    if provider == "openai-compatible":
        # Arbitrary operator-configured endpoints are opt-in, including private
        # endpoints; do not reuse another provider's key or accept request URLs.
        url = config.openai_compatible_base_url
        parsed = urlsplit(url or "")
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("OPENAI_COMPATIBLE_BASE_URL must be an explicit HTTP(S) API URL")
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_COMPATIBLE_API_KEY must be set for the selected endpoint")
        return OpenAILLM(api_key=api_key, model=config.llm_model, base_url=url)

    providers = {"openai": OpenAILLM, "groq": GroqLLM, "anthropic": AnthropicLLM}
    adapter = providers.get(provider)
    if adapter is None:
        return None
    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    if not api_key:
        return None
    return adapter(api_key=api_key, model=config.llm_model)
