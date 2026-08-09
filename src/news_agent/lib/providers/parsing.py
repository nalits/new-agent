"""Helpers for parsing Amazon Bedrock LLM responses."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from news_agent.errors import LLMResponseError
from news_agent.lib.result import NewsClassification, SentimentOutput, TokenUsage

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _as_non_negative_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if value < 0:
        return default
    return int(value)


def extract_text(response: dict[str, Any]) -> str:
    """Extract assistant text from a Bedrock Converse response."""
    try:
        content = response["output"]["message"]["content"]
    except KeyError as exc:
        raise LLMResponseError("LLM response missing 'output.message.content'") from exc

    texts: list[str] = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            texts.append(block["text"])

    if not texts:
        raise LLMResponseError("LLM response contained no text content")
    return "\n".join(texts)


def extract_usage(response: dict[str, Any]) -> TokenUsage:
    """Extract token usage, defaulting missing fields to zero."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

    input_tokens = _as_non_negative_int(usage.get("inputTokens"))
    output_tokens = _as_non_negative_int(usage.get("outputTokens"))
    total_tokens = _as_non_negative_int(
        usage.get("totalTokens"),
        default=input_tokens + output_tokens,
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def extract_stop_reason(response: dict[str, Any]) -> str | None:
    """Return Converse ``stopReason`` when it is a non-empty string."""
    stop_reason = response.get("stopReason")
    if isinstance(stop_reason, str) and stop_reason:
        return stop_reason
    return None


def extract_latency_ms(response: dict[str, Any]) -> int | None:
    """Return Converse ``metrics.latencyMs`` when it is a non-negative number."""
    metrics = response.get("metrics")
    if not isinstance(metrics, dict):
        return None
    latency_ms = _as_non_negative_int(metrics.get("latencyMs"), default=-1)
    return latency_ms if latency_ms >= 0 else None


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, tolerating markdown fences."""
    stripped = text.strip()
    match = _JSON_FENCE_RE.search(stripped)
    if match is not None:
        stripped = match.group(1).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("LLM response was not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError("LLM response JSON was not an object")
    return parsed


def parse_sentiment_response(text: str) -> SentimentOutput:
    """Parse and validate a sentiment JSON object from LLM text."""
    parsed = parse_json_response(text)
    try:
        return SentimentOutput.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseError(
            f"LLM sentiment response was invalid: {exc.errors()[0]['msg']}"
        ) from exc


def parse_news_classification(text: str) -> NewsClassification:
    """Parse and validate a news-classification JSON object from LLM text."""
    parsed = parse_json_response(text)
    try:
        return NewsClassification.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseError(
            f"LLM news classification was invalid: {exc.errors()[0]['msg']}"
        ) from exc
