"""Helpers for parsing Amazon Bedrock LLM responses."""

import json
import re
from typing import Any

from news_agent.errors import LLMResponseError

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_text(response: dict[str, Any]) -> str:
    """Extract the assistant text from a Bedrock ``converse`` response.

    Args:
        response: The raw ``converse`` response dict.

    Raises:
        LLMResponseError: If the response contains no text content.

    Returns:
        The concatenated assistant text.
    """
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


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating markdown fences.

    Args:
        text: The raw LLM response text.

    Raises:
        LLMResponseError: If the text does not contain a JSON object.

    Returns:
        The parsed JSON object.
    """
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
