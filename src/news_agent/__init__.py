"""News summarization and sentiment analysis powered by Amazon Bedrock LLMs."""

from news_agent.errors import (
    FetchError,
    InvalidPayloadError,
    LLMResponseError,
    UnsupportedProviderError,
)
from news_agent.lib.news import process_payload
from news_agent.lib.payload import Mode, Payload

__all__ = [
    "FetchError",
    "InvalidPayloadError",
    "LLMResponseError",
    "Mode",
    "Payload",
    "UnsupportedProviderError",
    "process_payload",
]
