"""Factory for Bedrock LLM providers."""

from news_agent.config import get_llm_model_id, get_llm_provider
from news_agent.errors import UnsupportedProviderError
from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.claude import ClaudeProvider
from news_agent.lib.providers.nvidia import NvidiaProvider
from news_agent.lib.providers.openai import OpenAIProvider

SUPPORTED_PROVIDERS = ("claude", "nvidia", "openai")


def create_provider(provider: str | None = None) -> BaseProvider:
    """Create a provider from ``provider`` or ``LLM_PROVIDER``."""
    name = (provider if provider is not None else get_llm_provider()).strip().lower()
    model_id = get_llm_model_id()

    if name == "claude":
        return ClaudeProvider(model_id=model_id)
    if name == "nvidia":
        return NvidiaProvider(model_id=model_id)
    if name == "openai":
        return OpenAIProvider(model_id=model_id)
    raise UnsupportedProviderError(
        f"Unsupported provider: {name!r}; expected one of {SUPPORTED_PROVIDERS}"
    )
