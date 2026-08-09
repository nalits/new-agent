"""Factory for Bedrock LLM providers."""

from __future__ import annotations

import logging

from news_agent.config import get_settings
from news_agent.enums import LLMProvider
from news_agent.errors import UnsupportedProviderError
from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.claude import ClaudeProvider
from news_agent.lib.providers.nvidia import NvidiaProvider
from news_agent.lib.providers.openai import OpenAIProvider

logger = logging.getLogger(__name__)


def parse_provider_name(name: str) -> LLMProvider:
    """Parse a provider name into :class:`LLMProvider`.

    Args:
        name: Provider name from configuration or an explicit factory argument.

    Returns:
        Matching provider enum member.

    Raises:
        UnsupportedProviderError: If ``name`` is not a supported provider.
    """
    normalized = name.strip().lower()
    try:
        return LLMProvider(normalized)
    except ValueError as exc:
        valid = tuple(item.value for item in LLMProvider)
        raise UnsupportedProviderError(
            f"Unsupported provider: {normalized!r}; expected one of {valid}"
        ) from exc


def create_provider(provider: str | LLMProvider | None = None) -> BaseProvider:
    """Create a provider from ``provider`` or the configured ``LLM_PROVIDER``.

    Args:
        provider: Optional explicit provider name or enum. When omitted, the
            value from :func:`news_agent.config.get_settings` is used.

    Returns:
        Concrete Bedrock provider bound to the configured model ID.
    """
    settings = get_settings()
    if provider is None:
        resolved = settings.llm_provider
    elif isinstance(provider, LLMProvider):
        resolved = provider
    else:
        resolved = parse_provider_name(provider)

    logger.info(
        "creating LLM provider name=%s model_id=%s",
        resolved.value,
        settings.llm_model_id,
    )
    match resolved:
        case LLMProvider.CLAUDE:
            return ClaudeProvider(model_id=settings.llm_model_id)
        case LLMProvider.NVIDIA:
            return NvidiaProvider(model_id=settings.llm_model_id)
        case LLMProvider.OPENAI:
            return OpenAIProvider(model_id=settings.llm_model_id)
        case _ as unreachable:
            raise NotImplementedError(unreachable)
