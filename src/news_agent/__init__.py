"""News summarization and sentiment analysis powered by Amazon Bedrock LLMs."""

from news_agent.enums import LLMProvider, Mode, SentimentLabel
from news_agent.errors import (
    ConfigError,
    FetchError,
    InvalidPayloadError,
    LLMResponseError,
    StorageError,
    UnsupportedProviderError,
)
from news_agent.lib.news import process_payload
from news_agent.lib.payload import Payload
from news_agent.lib.result import LLMInput, ProcessResult, SentimentOutput

__all__ = [
    "ConfigError",
    "FetchError",
    "InvalidPayloadError",
    "LLMInput",
    "LLMProvider",
    "LLMResponseError",
    "Mode",
    "Payload",
    "ProcessResult",
    "SentimentLabel",
    "SentimentOutput",
    "StorageError",
    "UnsupportedProviderError",
    "process_payload",
]
