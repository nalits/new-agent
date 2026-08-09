"""Payload model and validation for the news-agent CLI and Lambda handler."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

from news_agent.errors import InvalidPayloadError


class Mode(str, Enum):
    """Supported processing modes."""

    SUMMARY = "summary"
    SENTIMENT = "sentiment"


@dataclass(frozen=True, slots=True)
class Payload:
    """A validated news-agent request.

    Attributes:
        mode: The processing mode.
        text: The news text (``summary`` may also use ``url``).
        url: The news article URL (``summary`` mode only).
    """

    mode: Mode
    text: str | None = None
    url: str | None = None


def _optional_str_field(raw: dict[str, Any], name: str) -> str | None:
    value = raw.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InvalidPayloadError(f"Field '{name}' must be a non-empty string")
    return value


def parse_payload(raw: dict[str, Any]) -> Payload:
    """Validate a raw JSON payload and convert it into a :class:`Payload`.

    Args:
        raw: The decoded JSON payload, e.g. ``{"mode": "summary", "text": "..."}``.

    Raises:
        InvalidPayloadError: If the payload violates any constraint.

    Returns:
        The validated payload.
    """
    mode_raw = raw.get("mode")
    if not isinstance(mode_raw, str):
        raise InvalidPayloadError("Missing required field 'mode'")
    try:
        mode = Mode(mode_raw)
    except ValueError as exc:
        valid = ", ".join(f"'{item.value}'" for item in Mode)
        raise InvalidPayloadError(f"Invalid mode: {mode_raw!r}; expected one of {valid}") from exc

    text = _optional_str_field(raw, "text")
    url = _optional_str_field(raw, "url")

    if mode is Mode.SENTIMENT:
        if url is not None:
            raise InvalidPayloadError("Mode 'sentiment' accepts text only; 'url' is not supported")
        if text is None:
            raise InvalidPayloadError("Mode 'sentiment' requires 'text'")
        return Payload(mode=mode, text=text)

    if text is not None and url is not None:
        raise InvalidPayloadError("Provide either 'text' or 'url', not both")
    if text is None and url is None:
        raise InvalidPayloadError("Mode 'summary' requires either 'text' or 'url'")
    return Payload(mode=mode, text=text, url=url)
