"""Single model-provider selection policy for SDK, API and classifiers."""

import ipaddress
import logging
import os
from typing import Optional
from urllib.parse import urlsplit

from hippocampai.adapters.fallback import FallbackLLM
from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.adapters.provider_anthropic import AnthropicLLM
from hippocampai.adapters.provider_groq import GroqLLM
from hippocampai.adapters.provider_ollama import OllamaLLM
from hippocampai.adapters.provider_openai import OpenAILLM
from hippocampai.config import Config

logger = logging.getLogger(__name__)

# Explicit OpenAI-compatible providers/presets. All still require explicit
# operator opt-in via ALLOW_CLOUD=true; private endpoints are supported when
# configured by the operator.
_COMPATIBLE_PROVIDERS = frozenset(
    {
        "openai-compatible",
        "vllm",
        "sglang",
        "openrouter",
        "deepseek",
        "qwen",
        "lmstudio",
        "litellm",
        "custom",
    }
)
_COMPATIBLE_DEFAULT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
}


def _env_name(provider: str, suffix: str) -> str:
    return f"{provider.upper().replace('-', '_')}_{suffix}"


def _is_loopback_host(hostname: str) -> bool:
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _validate_compatible_url(url: Optional[str]) -> str:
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
    return url  # type: ignore[return-value]


def _resolve_compatible_base_url(provider: str, config: Config) -> str:
    env_base = os.getenv(_env_name(provider, "BASE_URL"))
    url = config.openai_compatible_base_url or env_base
    if not url and provider in _COMPATIBLE_DEFAULT_BASE_URLS:
        url = _COMPATIBLE_DEFAULT_BASE_URLS[provider]
    if not url:
        raise ValueError(
            f"Provider {provider!r} requires an explicit endpoint: set "
            "OPENAI_COMPATIBLE_BASE_URL or "
            f"{_env_name(provider, 'BASE_URL')}"
        )
    return _validate_compatible_url(url)


def _resolve_compatible_api_key(provider: str, url: str) -> str:
    api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY") or os.getenv(_env_name(provider, "API_KEY"))
    if api_key:
        return api_key
    # Local inference servers (vLLM/SGLang/LM Studio) commonly run without an
    # API key; permit loopback-only endpoints while requiring a key for remote
    # hosts and named cloud presets.
    hostname = urlsplit(url).hostname or ""
    if provider in {
        "openai-compatible",
        "vllm",
        "sglang",
        "lmstudio",
        "litellm",
        "custom",
    } and _is_loopback_host(hostname):
        return "local-no-key"
    raise ValueError(
        "OPENAI_COMPATIBLE_API_KEY must be set for the selected endpoint "
        f"(or {_env_name(provider, 'API_KEY')})"
    )


def _create_adapter(config: Config, provider: str, model: str) -> Optional[BaseLLM]:
    if provider == "none":
        return None
    if provider == "ollama":
        return OllamaLLM(model=model, base_url=config.llm_base_url)
    if not config.allow_cloud:
        return None

    if provider in _COMPATIBLE_PROVIDERS:
        # Arbitrary operator-configured endpoints are opt-in, including private
        # endpoints; do not reuse another provider's key or accept request URLs.
        url = _resolve_compatible_base_url(provider, config)
        api_key = _resolve_compatible_api_key(provider, url)
        return OpenAILLM(api_key=api_key, model=model, base_url=url)

    providers = {"openai": OpenAILLM, "groq": GroqLLM, "anthropic": AnthropicLLM}
    adapter = providers.get(provider)
    if adapter is None:
        return None
    cloud_key = os.getenv(f"{provider.upper()}_API_KEY")
    if not cloud_key:
        return None
    return adapter(api_key=cloud_key, model=model)


def _configure_adapter(adapter: Optional[BaseLLM], config: Config, provider: str) -> None:
    if adapter is None:
        return
    configure = getattr(adapter, "configure_runtime", None)
    if not callable(configure):
        return
    configure(
        provider,
        timeout_seconds=getattr(config, "llm_request_timeout_seconds", None),
        stream_timeout_seconds=getattr(config, "llm_stream_timeout_seconds", None),
    )


def create_llm(config: Config) -> Optional[BaseLLM]:
    """Create the selected adapter plus an explicitly configured fallback chain."""
    provider = config.llm_provider.strip().lower()
    primary_model = config.llm_model
    primary = _create_adapter(config, provider, primary_model)
    _configure_adapter(primary, config, provider)
    fallback_provider = (getattr(config, "llm_fallback_provider", None) or "").strip().lower()
    if primary is None or not fallback_provider or fallback_provider == "none":
        return primary

    fallback_model = getattr(config, "llm_fallback_model", None) or primary_model
    if fallback_provider == provider and fallback_model == primary_model:
        return primary
    try:
        fallback = _create_adapter(config, fallback_provider, fallback_model)
        _configure_adapter(fallback, config, fallback_provider)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Explicit LLM fallback provider %s is unavailable (%s); using primary only",
            fallback_provider,
            type(exc).__name__,
        )
        return primary
    if fallback is None:
        logger.warning(
            "Explicit LLM fallback provider %s could not be constructed "
            "(missing cloud consent/key or unknown provider); using primary only",
            fallback_provider,
        )
        return primary
    return FallbackLLM(
        primary=primary,
        fallback=fallback,
        primary_name=provider,
        fallback_name=fallback_provider,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
