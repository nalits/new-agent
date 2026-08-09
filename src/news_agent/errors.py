"""Exceptions raised by the package."""


class NewsAgentError(RuntimeError):
    """Base error for all application failures."""


class InvalidPayloadError(NewsAgentError):
    """Raised when a payload is malformed or violates mode constraints."""


class FetchError(NewsAgentError):
    """Raised when a news article cannot be fetched or parsed."""


class LLMResponseError(NewsAgentError):
    """Raised when an LLM response cannot be parsed."""


class UnsupportedProviderError(NewsAgentError):
    """Raised when an unknown LLM provider is requested."""


class ConfigError(NewsAgentError):
    """Raised when environment configuration is missing or invalid."""


class StorageError(NewsAgentError):
    """Raised when a news article cannot be archived to S3."""
