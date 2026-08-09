"""Closed sets of allowed values."""

from __future__ import annotations

from enum import Enum


class Mode(str, Enum):
    """Processing mode requested by the caller."""

    SUMMARY = "summary"
    SENTIMENT = "sentiment"


class LLMProvider(str, Enum):
    """Supported Amazon Bedrock LLM providers."""

    NVIDIA = "nvidia"
    CLAUDE = "claude"
    OPENAI = "openai"


class SentimentLabel(str, Enum):
    """Allowed sentiment classifications returned by the model."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
