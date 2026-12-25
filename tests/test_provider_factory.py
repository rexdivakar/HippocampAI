"""No network or model downloads: verify provider selection and consent."""

from unittest.mock import MagicMock

import pytest

from hippocampai.adapters import factory
from hippocampai.config import Config


@pytest.mark.parametrize("provider", ["none", "openai", "groq", "anthropic", "openai-compatible"])
def test_disabled_cloud_does_not_construct_remote_adapter(monkeypatch, provider):
    adapter = MagicMock()
    for name in ("OpenAILLM", "GroqLLM", "AnthropicLLM"):
        monkeypatch.setattr(factory, name, adapter)
    config = Config()
    config.llm_provider = provider
    config.allow_cloud = False
    assert factory.create_llm(config) is None
    adapter.assert_not_called()


def test_compatible_endpoint_uses_own_key_and_base_url(monkeypatch):
    adapter = MagicMock()
    monkeypatch.setattr(factory, "OpenAILLM", adapter)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "test-only")
    config = Config()
    config.llm_provider = "openai-compatible"
    config.allow_cloud = True
    config.llm_model = "local-model"
    config.openai_compatible_base_url = "http://inference.example.invalid/v1"
    assert factory.create_llm(config) is adapter.return_value
    adapter.assert_called_once_with(
        api_key="test-only", model="local-model",
        base_url="http://inference.example.invalid/v1",
    )


def test_compatible_requires_explicit_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "test-only")
    config = Config()
    config.llm_provider = "openai-compatible"
    config.allow_cloud = True
    config.openai_compatible_base_url = None
    with pytest.raises(ValueError, match="OPENAI_COMPATIBLE_BASE_URL"):
        factory.create_llm(config)
