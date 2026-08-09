"""Typed results returned by the news-agent Lambda and CLI."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from news_agent.enums import LLMProvider, Mode, SentimentLabel

ArticleSource = Literal["text", "url"]


class LLMInput(BaseModel):
    """Prompts sent to the Bedrock Converse API."""

    model_config = ConfigDict(frozen=True)

    system: str
    user: str


class SentimentOutput(BaseModel):
    """Structured sentiment analysis returned when ``mode`` is ``sentiment``."""

    model_config = ConfigDict(frozen=True)

    sentiment: SentimentLabel
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)

    @field_validator("confidence", mode="before")
    @classmethod
    def _reject_bool_confidence(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("confidence must be a number between 0 and 1")
        return value

    @field_validator("rationale", mode="before")
    @classmethod
    def _strip_rationale(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class TokenUsage(BaseModel):
    """Token counts reported by Bedrock Converse."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class LLMCallResult(BaseModel):
    """Raw outcome of a single Bedrock Converse invocation."""

    model_config = ConfigDict(frozen=True)

    text: str
    usage: TokenUsage
    model_id: str
    stop_reason: str | None = None
    latency_ms: int | None = None


class ProcessResult(BaseModel):
    """Well-defined news-agent response for Lambda and the CLI."""

    model_config = ConfigDict(frozen=True)

    mode: Mode
    source: ArticleSource
    url: str | None
    llm_input: LLMInput
    output: str | SentimentOutput
    input_tokens_used: int
    output_tokens_used: int
    total_tokens_used: int
    model_id: str
    provider: LLMProvider
    stop_reason: str | None = None
    latency_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the public Lambda / CLI JSON object."""
        return self.model_dump(mode="json")
