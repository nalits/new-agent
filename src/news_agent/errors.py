"""Exceptions raised by the news-agent package."""


class NewsAgentError(RuntimeError):
    """Base error for all news-agent failures."""


class InvalidPayloadError(NewsAgentError):
    """Raised when a payload is malformed or violates the mode constraints."""


class FetchError(NewsAgentError):
    """Raised when a news article cannot be fetched or parsed."""


class LLMResponseError(NewsAgentError):
    """Raised when an LLM response cannot be parsed."""


class UnsupportedProviderError(NewsAgentError):
    """Raised when an unknown LLM provider is requested."""


class ConfigError(NewsAgentError):
    """Raised when environment configuration is missing or invalid."""
