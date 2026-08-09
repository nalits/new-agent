"""Helpers for parsing Amazon Bedrock LLM responses."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from news_agent.errors import LLMResponseError
from news_agent.lib.result import SentimentOutput, TokenUsage

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _as_non_negative_int(value: object, default: int = 0) -> int:
    """Coerce ``value`` to a non-negative int, otherwise return ``default``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if value < 0:
        return default
    return int(value)


def extract_text(response: dict[str, Any]) -> str:
    """Extract assistant text from a Bedrock Converse response.

    Args:
        response: Raw Converse API response.

    Returns:
        Concatenated assistant text blocks.

    Raises:
        LLMResponseError: If the response has no usable text content.
    """
    logger.info("extracting assistant text from bedrock response")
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
    logger.info(
        "extracted assistant text blocks=%s chars=%s", len(texts), sum(len(t) for t in texts)
    )
    return "\n".join(texts)


def extract_usage(response: dict[str, Any]) -> TokenUsage:
    """Extract token usage from a Bedrock Converse response.

    Missing or malformed usage fields default to zero rather than failing the
    request, so callers still receive model output.

    Args:
        response: Raw Converse API response.

    Returns:
        Token counts, using ``input + output`` when ``totalTokens`` is absent.
    """
    usage = response.get("usage")
    if not isinstance(usage, dict):
        logger.info("bedrock response missing usage; defaulting token counts to 0")
        return TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

    input_tokens = _as_non_negative_int(usage.get("inputTokens"))
    output_tokens = _as_non_negative_int(usage.get("outputTokens"))
    total_tokens = _as_non_negative_int(
        usage.get("totalTokens"),
        default=input_tokens + output_tokens,
    )
    logger.info(
        "extracted token usage input_tokens=%s output_tokens=%s total_tokens=%s",
        input_tokens,
        output_tokens,
        total_tokens,
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def extract_stop_reason(response: dict[str, Any]) -> str | None:
    """Return Converse ``stopReason`` when it is a string."""
    stop_reason = response.get("stopReason")
    if isinstance(stop_reason, str) and stop_reason:
        logger.info("bedrock stop_reason=%s", stop_reason)
        return stop_reason
    logger.info("bedrock stop_reason not present")
    return None


def extract_latency_ms(response: dict[str, Any]) -> int | None:
    """Return Converse ``metrics.latencyMs`` when it is a non-negative number."""
    metrics = response.get("metrics")
    if not isinstance(metrics, dict):
        logger.info("bedrock metrics not present")
        return None
    latency_ms = _as_non_negative_int(metrics.get("latencyMs"), default=-1)
    if latency_ms < 0:
        logger.info("bedrock latency_ms not present")
        return None
    logger.info("bedrock latency_ms=%s", latency_ms)
    return latency_ms


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, tolerating markdown fences.

    Args:
        text: Raw assistant text.

    Returns:
        Parsed JSON object.

    Raises:
        LLMResponseError: If the text is not a JSON object.
    """
    logger.info("parsing JSON from LLM text chars=%s", len(text))
    stripped = text.strip()
    match = _JSON_FENCE_RE.search(stripped)
    if match is not None:
        logger.info("stripped markdown JSON fence from LLM text")
        stripped = match.group(1).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("LLM response was not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError("LLM response JSON was not an object")
    logger.info("parsed JSON object keys=%s", sorted(parsed))
    return parsed


def parse_sentiment_response(text: str) -> SentimentOutput:
    """Parse and validate a sentiment JSON object from LLM text.

    Args:
        text: Raw assistant text expected to contain sentiment JSON.

    Returns:
        Validated :class:`SentimentOutput`.

    Raises:
        LLMResponseError: If required fields are missing or invalid.
    """
    logger.info("validating sentiment JSON")
    parsed = parse_json_response(text)
    try:
        output = SentimentOutput.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseError(
            f"LLM sentiment response was invalid: {exc.errors()[0]['msg']}"
        ) from exc
    logger.info(
        "sentiment validated label=%s confidence=%s",
        output.sentiment.value,
        output.confidence,
    )
    return output
